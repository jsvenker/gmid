"""Example 3.6: sizing with contours in the JD-L plane.

Book: an IGS with CL = 1 pF and fu = 100 MHz, which needs fT >= 1 GHz (FO >= 10), VDS = 0.6 V, VSB = 0. The largest gain at fT = 1 GHz
is 102 in the 65 nm process (Table 3.7); for the reduced gains |Av0| = 50 and 80 size the circuit for maximum fan-out and for minimum current
(four designs): a current-density sweep gives the gm/ID and L values. (Table 3.9, maximum FO: gain 50: L = 0.240 µm, W = 6.479 µm, ID = 50.74 µA,
FO = 68.0, gm/ID = 12.38 S/A; gain 80: 0.340 µm, 17.41 µm, 36.59 µA, 21.2, 17.17 S/A; Table 3.10, minimum current: gm/ID = 28.53 / 27.02 S/A,
L = 0.158 / 0.233 µm, ID = 22.02 / 23.26 µA, W = 88.90 / 71.02 µm.)
"""

import warnings

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from _igs_tradeoff import COLORS, FAN_OUT_MIN, SHORT, crossing, devices, simulate_igs
from bookkit import Report, eng, figure, tech

FU = 100e6
CL = 1e-12
FT_MIN = FAN_OUT_MIN * FU
GAINS = [50.0, 80.0]
FT_TARGETS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]  # GHz, the book's Table 3.7
JD_AXIS = np.logspace(-4, 2, 361)  # A/m: the book's 1e-10 to 1e-4 A/µm
L_STUDY_MAX = 5e-6


def l_axis(mos):
    return np.geomspace(mos.L[0], L_STUDY_MAX, 260)


def grids(mos):
    """gm/ID, gain and fT on the (L, JD) grid: the book's `lookup(nch,'GM_GDS','ID_W',JDx,'L',Ly)`."""
    L, JD = l_axis(mos)[:, None], JD_AXIS[None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dict(gm_id=mos.lookup("GM_ID", ID_W=JD, L=L), gain=mos.lookup("GM_GDS", ID_W=JD, L=L), ft=mos.lookup("GM_CGG", ID_W=JD, L=L) / (2 * np.pi))


def contour_L(mos, Z, target):
    """The gate length of the `target` contour of Z(L, JD) at every current density (the contour line as a function of JD)."""
    return crossing(l_axis(mos), Z, target)


def at_points(mos, jd, L):
    """Everything the design needs at (JD, L) points, from the lookups (the book's diag(lookup(...)))."""
    ok = np.isfinite(L)
    out = {k: np.full(len(jd), np.nan) for k in ("gm_id", "gain", "ft", "VGS")}
    if ok.any():
        j, l = jd[ok], L[ok]
        out["gm_id"][ok] = mos.lookup("GM_ID", ID_W=j, L=l)
        out["gain"][ok] = mos.lookup("GM_GDS", ID_W=j, L=l)
        out["ft"][ok] = mos.lookup("GM_CGG", ID_W=j, L=l) / (2 * np.pi)
        out["VGS"][ok] = mos.lookup_vgs(ID_W=j, L=l)
    return out


def solve_L(mos, quantity, target, jd, guess):
    """L at which a lookup quantity equals the target at a current density; None if there is no sign change near the guess."""
    f = lambda L: float(mos.lookup(quantity, ID_W=jd, L=L)) - target
    lo, hi = max(guess * 0.95, mos.L[0]), min(guess * 1.05, mos.L[-1])
    for _ in range(4):
        a, b = f(lo), f(hi)
        if np.isfinite(a) and np.isfinite(b) and a * b <= 0:
            return brentq(f, lo, hi, xtol=1e-12)
        lo, hi = max(lo * 0.9, mos.L[0]), min(hi * 1.1, mos.L[-1])
    return None


def table_3_7(mos, grid):
    """Largest gain on the fT = target contour for each target: the book's `[a2 b2] = max(Av)` search, refined by a 1-D search."""
    rows = []
    for target in FT_TARGETS:
        Lc = contour_L(mos, grid["ft"], target * 1e9)
        pts = at_points(mos, JD_AXIS, Lc)
        if not np.isfinite(pts["gain"]).any():
            rows.append(None)
            continue
        k = int(np.nanargmax(pts["gain"]))
        best = dict(jd=JD_AXIS[k], L=Lc[k], gain=pts["gain"][k])
        if 0 < k < len(JD_AXIS) - 1:
            def neg(x):
                jd = np.exp(x)
                L = solve_L(mos, "GM_CGG", target * 1e9 * 2 * np.pi, jd, Lc[k])
                return 0.0 if L is None else -float(mos.lookup("GM_GDS", ID_W=jd, L=L))
            res = minimize_scalar(neg, bounds=(np.log(JD_AXIS[k - 1]), np.log(JD_AXIS[k + 1])), method="bounded", options=dict(xatol=1e-7))
            L = solve_L(mos, "GM_CGG", target * 1e9 * 2 * np.pi, float(np.exp(res.x)), Lc[k])
            if L is not None and -res.fun > best["gain"]:
                best = dict(jd=float(np.exp(res.x)), L=L, gain=-res.fun)
        best["gm_id"] = float(mos.lookup("GM_ID", ID_W=best["jd"], L=best["L"]))
        best["VGS"] = float(mos.lookup_vgs(ID_W=best["jd"], L=best["L"]))
        best["at_L_limit"] = bool(best["L"] >= L_STUDY_MAX * 0.995)
        rows.append(best)
    return rows


def gain_locus(mos, grid, G):
    """The designs on the |Av0| = G contour with fT >= 1 GHz: at each JD the contour's L, then the fan-out, gm/ID, ID and W for gm = 2 pi fu CL."""
    gm = 2 * np.pi * FU * CL
    Lc = contour_L(mos, grid["gain"], G)
    pts = at_points(mos, JD_AXIS, Lc)
    fo = pts["ft"] / FU
    mask = np.isfinite(fo) & (fo >= FAN_OUT_MIN)
    return dict(L=Lc, FO=fo, gm_id=pts["gm_id"], VGS=pts["VGS"], mask=mask, ID=gm / pts["gm_id"], W=gm / pts["gm_id"] / JD_AXIS, gm=gm)


def refine_designs(mos, locus, G):
    """Maximum fan-out and minimum current on the locus (JD grid), each refined by a root or 1-D search along the contour."""
    gm = locus["gm"]
    idx = np.nonzero(locus["mask"])[0]
    if len(idx) == 0:
        return None

    def design(jd, L):
        gmid = float(mos.lookup("GM_ID", ID_W=jd, L=L))
        ft = float(mos.lookup("GM_CGG", ID_W=jd, L=L)) / (2 * np.pi)
        ID = gm / gmid
        return dict(jd=jd, L=L, gm_id=gmid, FO=ft / FU, ft=ft, ID=ID, W=ID / jd, VGS=float(mos.lookup_vgs(ID_W=jd, L=L)), gain=float(mos.lookup("GM_GDS", ID_W=jd, L=L)),
                    cdd_w=float(mos.lookup("CDD_W", ID_W=jd, L=L)))

    def L_at(jd, guess):
        return solve_L(mos, "GM_GDS", G, jd, guess)

    # maximum fan-out
    k = idx[int(np.argmax(locus["FO"][idx]))]
    jd_k, best = JD_AXIS[k], None
    if 0 < k < len(JD_AXIS) - 1 and np.isfinite(locus["FO"][k - 1]) and np.isfinite(locus["FO"][k + 1]):
        def neg_fo(x):
            jd = float(np.exp(x))
            L = L_at(jd, locus["L"][k])
            return 0.0 if L is None else -float(mos.lookup("GM_CGG", ID_W=jd, L=L)) / (2 * np.pi * FU)
        res = minimize_scalar(neg_fo, bounds=(np.log(JD_AXIS[k - 1]), np.log(JD_AXIS[k + 1])), method="bounded", options=dict(xatol=1e-7))
        jd_k = float(np.exp(res.x))
    L_k = L_at(jd_k, locus["L"][k])
    max_fo = design(jd_k, L_k)
    # minimum current: the largest gm/ID with FO >= 10, at the end of the masked stretch
    m = idx[int(np.argmax(locus["gm_id"][idx]))]
    jd_m, L_m = JD_AXIS[m], locus["L"][m]
    out_of_mask = [x for x in (m - 1, m + 1) if 0 <= x < len(JD_AXIS) and not locus["mask"][x] and np.isfinite(locus["L"][x])]
    if out_of_mask:
        other = out_of_mask[0]

        def fo_minus(x):
            jd = float(np.exp(x))
            L = L_at(jd, locus["L"][m])
            return float("nan") if L is None else float(mos.lookup("GM_CGG", ID_W=jd, L=L)) / (2 * np.pi * FU) - FAN_OUT_MIN
        a, b = np.log(JD_AXIS[m]), np.log(JD_AXIS[other])
        fa, fb = fo_minus(a), fo_minus(b)
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0:
            jd_m = float(np.exp(brentq(fo_minus, a, b, xtol=1e-9)))
            L_m = L_at(jd_m, locus["L"][m])
    min_i = design(jd_m, L_m)
    return dict(max_fo=max_fo, min_i=min_i)


def main():
    gm = 2 * np.pi * FU * CL
    rep = Report("3.6", "Sizing using contours in the JD-L plane", pages="132-140")
    rep.text(f"""
        Book: an IGS with CL = {eng(CL, 'F')} and fu = {eng(FU, 'Hz')}, so fT of at least {FT_MIN / 1e9:g} GHz (FO of at least {FAN_OUT_MIN}); gm = 2π·fu·CL = {eng(gm, 'S')}. The design variables are the current density JD and the gate length L:
        the contours of gm/ID, gain and fT in that plane (Figure 3.18) give, for fT = 1 GHz, the largest gain (Table 3.7: 102 at gm/ID = 20 S/A in the 65 nm process), and for the reduced gains {GAINS[0]:g} and {GAINS[1]:g} the designs
        of maximum fan-out (Table 3.9) and minimum current (Table 3.10), four in all, with VDS = half the supply and VSB = 0. The contours are found here on a grid of {len(JD_AXIS)} current densities (1e-10 to 1e-4 A/µm) and
        260 gate lengths from Lmin to {L_STUDY_MAX * 1e6:g} µm, and refined by root finding along the contour where a design is read off.
    """)

    mos_all = devices()
    grid = {n: grids(m) for n, m in mos_all.items()}
    t37 = {n: table_3_7(mos_all[n], grid[n]) for n in mos_all}
    loci = {n: {G: gain_locus(mos_all[n], grid[n], G) for G in GAINS} for n in mos_all}
    designs = {n: {G: refine_designs(mos_all[n], loci[n][G], G) for G in GAINS} for n in mos_all}

    rep.heading("Device choice")
    i1 = FT_TARGETS.index(1.0)
    chosen = {}
    for G in GAINS:
        feas = [n for n in mos_all if designs[n][G] and mos_all[n].family == "lv"]  # 1.2 V supply: LV devices only
        chosen[G] = min(feas, key=lambda n: designs[n][G]["min_i"]["ID"]) if feas else None
    rows = {}
    for n, mos in mos_all.items():
        row = {"VDS (V)": mos.vdd / 2, "max abs(Av0) at fT = 1 GHz": t37[n][i1]["gain"] if t37[n][i1] else float("nan"),
               "gm/ID there (S/A)": t37[n][i1]["gm_id"] if t37[n][i1] else float("nan"), "L there (µm)": t37[n][i1]["L"] * 1e6 if t37[n][i1] else float("nan")}
        notes = []
        for G in GAINS:
            d = designs[n][G]
            row[f"gain {G:g}: min ID (µA)"] = d["min_i"]["ID"] * 1e6 if d else float("nan")
            row[f"gain {G:g}: gm/ID (S/A)"] = d["min_i"]["gm_id"] if d else float("nan")
            row[f"gain {G:g}: L (µm)"] = d["min_i"]["L"] * 1e6 if d else float("nan")
            row[f"gain {G:g}: max FO"] = d["max_fo"]["FO"] if d else float("nan")
            if not d:
                notes.append(f"gain {G:g} not reached at fT >= {FT_MIN / 1e9:g} GHz")
            elif chosen[G] == n:
                notes.append(f"least current at gain {G:g}")
        row["verdict"] = "; ".join(notes)
        rows[n] = row
    for n in rows:  # the book's supply is 1.2 V: an HV device is information only
        if tech.DEVICES[n][0] == "hv":
            rows[n]["verdict"] = "; ".join(x for x in ("needs a 3.3 V supply, information only", rows[n]["verdict"]) if x)
    first = next(n for n in rows if np.isfinite(rows[n][f"gain {GAINS[0]:g}: min ID (µA)"]))
    rows = {first: rows[first], **{k: v for k, v in rows.items() if k != first}}
    rep.candidates(rows, sorted({c for c in chosen.values() if c}),
                   caption=f"Each device at fT >= {FT_MIN / 1e9:g} GHz (fu = {eng(FU, 'Hz')}, FO >= {FAN_OUT_MIN}), CL = {eng(CL, 'F')}: the largest gain at fT = 1 GHz (Table 3.7), and for each reduced gain the design of least current "
                           f"(the largest gm/ID with FO >= {FAN_OUT_MIN}) and the largest fan-out. VDS = half the supply.")
    lines = []
    for G in GAINS:
        c = chosen[G]
        d = designs[c][G]["min_i"]
        lines.append(f"gain {G:g}: {c}, ID = {eng(d['ID'], 'A')} (gm/ID = {d['gm_id']:.1f} S/A, L = {d['L'] * 1e6:.3f} µm)")
    rep.text(f"""
        The deciding quantity is the current for the given gm, that is the largest gm/ID that still has a fan-out of {FAN_OUT_MIN}, on the contour of the wanted gain; maximum FO is the second design of each gain.
        A device must reach the gain at fT = 1 GHz: the largest gain at 1 GHz is {', '.join(f"{t37[n][i1]['gain']:.0f} ({n})" for n in mos_all if t37[n][i1])}. Least current: {'; '.join(lines)}.
        {''.join(f"The {n} cannot reach a gain of {G:g} at fT = 1 GHz. " for G in GAINS for n in mos_all if not designs[n][G])}
        Only the LV devices can be chosen, the book's supply being 1.2 V; the HV rows (VDS = {mos_all['sg13_hv_nmos'].vdd / 2:g} V) show what a 3.3 V supply would allow: {', '.join(f"gain {G:g}: {min((n for n in mos_all if designs[n][G] and mos_all[n].family == 'hv'), key=lambda n: designs[n][G]['min_i']['ID'])} with {eng(min(designs[n][G]['min_i']['ID'] for n in mos_all if designs[n][G] and mos_all[n].family == 'hv'), 'A')}" for G in GAINS)}.
    """)
    star = chosen[GAINS[0]]
    star_names = sorted({c for c in chosen.values()})

    rep.heading("Design")
    # Table 3.7 for the devices
    for n in star_names:
        rows37 = []
        for target, r in zip(FT_TARGETS, t37[n]):
            if r:
                rows37.append([target, r["gm_id"], r["jd"] * 1e-6 * 1e6, r["gain"], r["L"] * 1e6, r["VGS"], "L limit" if r["at_L_limit"] else ""])
        rep.table(["fT (GHz)", "gm/ID (S/A)", "JD (µA/µm)", "max abs(Av0)", "L (µm)", "VGS (V)", "Note"], rows37,
                  caption=f"{n}: the largest gain on each fT contour (the book's Table 3.7); the rows at L limit end at the longest length of the search, {L_STUDY_MAX * 1e6:g} µm.")
    fig, ax = figure()
    for n in mos_all:
        xs = [(t, r["gain"]) for t, r in zip(FT_TARGETS, t37[n]) if r]
        if xs:
            ax.loglog([x[0] for x in xs], [x[1] for x in xs], "o-", color=COLORS[n], label=n, markersize=3)
    ax.axvline(FT_MIN / 1e9, color="gray", linewidth=0.8)
    for G in GAINS:
        ax.axhline(G, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel("fT (GHz)")
    ax.set_ylabel("max abs(Av0) at that fT")
    ax.legend(fontsize=8)
    rep.figure(fig, "table3_7", "The largest gain on each fT contour (Table 3.7) for the four devices; the vertical line is the 1 GHz of this example, dotted lines the gains 50 and 80.")

    # Figure 3.18 and 3.19 for the winning device
    for n in star_names:
        mos, g = mos_all[n], grid[n]
        X, Y = np.log10(JD_AXIS * 1e-6), l_axis(mos) * 1e6
        fig, axes = figure(3, 1, size=(6.6, 9.6))
        for ax, key, levels, name in ((axes[0], "gm_id", [5, 10, 15, 20, 25, 30], "gm/ID (S/A)"), (axes[1], "gain", [20, 50, 80, 100, 150, 200, 300], "Aintr"),
                                      (axes[2], "ft", np.array([0.001, 0.01, 0.1, 1, 10]) * 1e9, "fT (GHz)")):
            Z = g[key] if key != "ft" else g[key]
            cs = ax.contour(X, Y, Z, levels=levels, colors="black", linewidths=0.9)
            ax.clabel(cs, fmt=(lambda v: f"{v / 1e9:g}") if key == "ft" else "%g", fontsize=7)
            ax.set_ylabel("L (µm)")
            ax.set_ylim(Y[0], min(Y[-1], 1.0 if "_lv_" in n else 2.0))
            ax.set_xlim(-10, -4)
            ax.set_title(name, fontsize=9, loc="right")
        axes[2].set_xlabel("log10(JD (A/µm))")
        for G in GAINS:
            for key, mark in (("max_fo", "o"), ("min_i", "+")):
                d = designs[n][G]
                if d:
                    for ax in axes:
                        ax.plot([np.log10(d[key]["jd"] * 1e-6)], [d[key]["L"] * 1e6], mark, color="tab:red", markersize=7)
        rep.figure(fig, f"fig3_18_{SHORT[n].replace(' ', '')}", f"Contours of constant gm/ID, intrinsic gain and fT in the JD-L plane for {n} (VDS = half the supply): the book's Figure 3.18; red marks: the designs below (o maximum fan-out, + minimum current).")
        # Figure 3.19: the combined contours for fT = 1 GHz
        fig, ax = figure(size=(6.6, 5))
        best = t37[n][i1]
        ax.contour(X, Y, g["ft"], levels=[FT_MIN], colors="black", linewidths=2.6)
        ax.contour(X, Y, g["gm_id"], levels=[15, 20, 25], colors="gray", linewidths=1.6)
        if best:
            cs = ax.contour(X, Y, g["gain"], levels=[best["gain"] * 0.999], colors="black", linewidths=0.9)
            ax.plot([np.log10(best["jd"] * 1e-6)], [best["L"] * 1e6], "o", mfc="none", color="black")
        for G, style in zip(GAINS, ("--", ":")):
            ax.contour(X, Y, g["gain"], levels=[G], colors="black", linewidths=1.2, linestyles=style)
        ax.set_xlim(-10, -4)
        ax.set_ylim(Y[0], min(Y[-1], 1.0 if "_lv_" in n else 2.5))
        ax.set_xlabel("log10(JD (A/µm))")
        ax.set_ylabel("L (µm)")
        from matplotlib.lines import Line2D
        ax.legend([Line2D([], [], color="black", lw=2.6), Line2D([], [], color="black", lw=0.9), Line2D([], [], color="black", ls="--"), Line2D([], [], color="black", ls=":"), Line2D([], [], color="gray", lw=1.6)],
                  ["fT = 1 GHz", f"max abs(Av0) = {best['gain']:.0f}" if best else "max", f"abs(Av0) = {GAINS[0]:g}", f"abs(Av0) = {GAINS[1]:g}", "gm/ID = 15, 20, 25 S/A"], fontsize=7, loc="upper left")
        ax.set_title(n, fontsize=9)
        rep.figure(fig, f"fig3_19_{SHORT[n].replace(' ', '')}", f"Contours of constant fT (1 GHz, bold), of the maximum gain and of the gains {GAINS[0]:g} and {GAINS[1]:g} (thin), and of gm/ID (gray) for {n}: the book's Figure 3.19.")

    # the four designs and Figures 3.20
    rows_a, rows_b = [], []
    for G in GAINS:
        n = chosen[G]
        mos = mos_all[n]
        loc, d = loci[n][G], designs[n][G]
        m = loc["mask"]
        fig, ax = figure(size=(6.4, 4))
        ax.plot(loc["gm_id"][m], loc["ID"][m] * 1e6, label="ID (µA)", color="tab:blue")
        ax.plot(loc["gm_id"][m], loc["FO"][m], "--", label="FO", color="black")
        ax.plot(loc["gm_id"][m], loc["W"][m] * 1e6, label="W (µm)", color="tab:green")
        ax.plot(loc["gm_id"][m], loc["L"][m] * 1e7, label="10·L (µm)", color="tab:red")
        ax.set_xlabel("gm/ID (S/A)")
        ax.set_ylim(0, None)
        ax.set_title(f"{n}, abs(Av0) = {G:g}", fontsize=9)
        ax.legend(fontsize=8)
        rep.figure(fig, f"fig3_20_{int(G)}", f"Drain current, width, 10·gate length and fan-out along the abs(Av0) = {G:g} contour where FO >= {FAN_OUT_MIN} ({n}, VDS = half the supply): the book's Figure 3.20.")
        for lab, key in (("max FO", "max_fo"), ("min current", "min_i")):
            x = d[key]
            rows_a.append([G, lab, n, x["gain"], x["L"] * 1e6, x["W"] * 1e6, x["ID"] * 1e6, x["FO"], x["gm_id"], x["VGS"]])
    # Tables 3.8, 3.9, 3.10 style
    rep.table(["abs(Av0)", "Design", "Device", "abs(Av0) found", "L (µm)", "W (µm)", "ID (µA)", "FO", "gm/ID (S/A)", "VGS (V)"], rows_a,
              caption="The four designs (the book's Tables 3.9 and 3.10 together): maximum fan-out and minimum current for each gain.")
    ends = []
    for G in GAINS:
        n = chosen[G]
        loc = loci[n][G]
        idx = np.nonzero(loc["mask"])[0]
        for lab, k in (("A (strong inversion end)", idx.max()), ("B (weak inversion end)", idx.min())):
            ends.append([G, lab, loc["gm_id"][k], loc["L"][k] * 1e6, loc["VGS"][k]])
    rep.table(["abs(Av0)", "Intersection of the gain contour with fT = 1 GHz", "gm/ID (S/A)", "L (µm)", "VGS (V)"], ends,
              caption="The ends of the contour stretch where FO >= 10 (the book's Table 3.8 for gain 80), on the contour grid.")

    rep.heading("ngspice check")
    sims = {}
    for G in GAINS:
        n = chosen[G]
        mos = mos_all[n]
        for lab, key in (("maxfo", "max_fo"), ("mini", "min_i")):
            x = designs[n][G][key]
            sims[(G, key)] = simulate_igs(f"ex3_06_g{int(G)}_{lab}", mos, x["W"], x["L"], x["ID"], CL, vgs=x["VGS"])
    for G in GAINS:
        n = chosen[G]
        rep.compare([x for lab, key in (("max FO", "max_fo"), ("min current", "min_i")) for x in (
            (f"{lab}: abs(Av0)", designs[n][G][key]["gain"], sims[(G, key)]["av0"]),
            (f"{lab}: gm/ID (S/A)", designs[n][G][key]["gm_id"], sims[(G, key)]["m1_gm"] / sims[(G, key)]["m1_id"]),
            (f"{lab}: fu (MHz)", FU / 1e6, sims[(G, key)]["fu"] / 1e6),
            (f"{lab}: VGS (V)", designs[n][G][key]["VGS"], sims[(G, key)]["m1_vgs"]),
            (f"{lab}: Cgg (fF)", designs[n][G][key]["W"] * mos_all[n].lookup("CGG_W", ID_W=designs[n][G][key]["jd"], L=designs[n][G][key]["L"]) * 1e15, sims[(G, key)]["m1_cgg"] * 1e15),
        )], caption=f"Gain {G:g}, {n}: lookup against ngspice (the book's Table 3.9 and 3.10 check). CL = {eng(CL, 'F')}.")
    cdd = {(G, k): designs[chosen[G]][G][k]["W"] * designs[chosen[G]][G][k]["cdd_w"] / CL for G in GAINS for k in ("max_fo", "min_i")}
    err = {key: 100 * (sims[key]["fu"] / FU - 1) for key in sims}
    rep.text(f"""
        The gains agree with the lookups to {max(abs(sims[k]['av0'] / designs[chosen[k[0]]][k[0]][k[1]]['gain'] - 1) for k in sims) * 100:.1f} % at most. The unity-gain frequencies are {min(err.values()):.1f} to {max(err.values()):.1f} % from the target
        (maximum fan-out designs {', '.join(f'{err[(G, "max_fo")]:+.1f} %' for G in GAINS)}; minimum-current designs {', '.join(f'{err[(G, "min_i")]:+.1f} %' for G in GAINS)}), because the sizing ignores the drain capacitance: Cdd/CL is
        {', '.join(f"{100 * cdd[(G, 'max_fo')]:.1f} %" for G in GAINS)} for the maximum-fan-out designs and {', '.join(f"{100 * cdd[(G, 'min_i')]:.1f} %" for G in GAINS)} for the minimum-current ones, which are the widest. The book's SPICE
        fu is 1 to 2 % low for its Table 3.9; Example 3.7 shows the correction.
    """)

    rep.heading("Differences from the book")
    lvn = t37["sg13_lv_nmos"][i1]
    rep.text(f"""
        The largest gain at fT = 1 GHz is {lvn['gain']:.0f} for the LV n-channel device (gm/ID = {lvn['gm_id']:.1f} S/A, L = {lvn['L'] * 1e6:.2f} µm), the book's 102; the book's gains of 50 and 80 are
        {'not within reach' if lvn['gain'] < min(GAINS) else 'only partly within reach' if lvn['gain'] < max(GAINS) else 'within reach'} of its n-channel counterpart here, and the winners are {', '.join(sorted({c for c in chosen.values()}))}.
        {' '.join(f"For gain {G:g} the choice is {chosen[G]}." for G in GAINS)}
        The book's maximum-gain design at fT = 1 GHz is at gm/ID = 20 S/A; the row of Table 3.7 of {chosen[GAINS[0]]} for 1 GHz is at gm/ID = {t37[chosen[GAINS[0]]][i1]['gm_id']:.1f} S/A. The minimum-current designs are at the
        weak-inversion end of the contour, as in the book (gm/ID 28.5 and 27.0 S/A): here {', '.join(f"{designs[chosen[G]][G]['min_i']['gm_id']:.1f}" for G in GAINS)} S/A. No specification is scaled: every LV device that
        reaches the gain at fT = 1 GHz is a candidate: {sum(1 for n in mos_all if designs[n][GAINS[0]] and mos_all[n].family == 'lv')} of the two do for gain {GAINS[0]:g} and {sum(1 for n in mos_all if designs[n][GAINS[1]] and mos_all[n].family == 'lv')} for gain {GAINS[1]:g}.
    """)

    for G in GAINS:
        for key in ("max_fo", "min_i"):
            x = designs[chosen[G]][G][key]
            for k, u in (("L", "m"), ("W", "m"), ("ID", "A"), ("FO", ""), ("gm_id", "S/A"), ("VGS", "V")):
                rep.value(f"g{int(G)}_{key}_{k}", x[k], u)
        rep.value(f"g{int(G)}_device", chosen[G])
    parts = []
    for G in GAINS:
        x = designs[chosen[G]][G]["min_i"]
        parts.append(f"|Av0| = {G:g}: {SHORT[chosen[G]]}, min ID = {eng(x['ID'], 'A')} (gm/ID = {x['gm_id']:.1f}, L = {x['L'] * 1e6:.2f} µm, W = {x['W'] * 1e6:.0f} µm)")
    rep.summary(f"IGS from JD-L contours, fu = {eng(FU, 'Hz')}, fT ≥ 1 GHz, gains {GAINS[0]:g} and {GAINS[1]:g}", "; ".join(parts) + "; four designs simulated", devices=sorted({c for c in chosen.values()}))
    rep.save()


if __name__ == "__main__":
    main()
