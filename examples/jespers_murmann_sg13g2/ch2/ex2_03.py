"""Example 2.3: EKV parameter extraction for real transistors.

Book: extract n, VT and IS for the characteristics of Figure 2.12 (a 10 µm wide n-channel device at three
lengths and three drain voltages) from the lookup tables with XTRACT, reconstruct ID(VGS) and gm/ID and compare
them with the table (Figures 2.13, 2.14). With the reference point at rho = 0.6 the agreement is good except in strong
inversion, where the basic model has no mobility degradation. Here: the same for IHP's four standard devices.
No device is chosen and nothing is simulated: the comparison is of the basic model with the tables.
"""

import numpy as np

from _ekv import ekv_curves, thermal_voltage, xtract, xtract_vds
from bookkit import Report, eng, figure, tech

W_PLOT = 10e-6  # Figure 2.12
# Lengths (µm) of the parameter tables, and the three that the figures use (the book's 60, 100 and 500 nm)
TABLE_L = {
    "sg13_lv_nmos": [0.13, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0],
    "sg13_lv_pmos": [0.13, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0],
    "sg13_hv_nmos": [0.45, 0.5, 0.6, 0.8, 1.0, 2.0, 3.0],
    "sg13_hv_pmos": [0.4, 0.5, 0.6, 0.8, 1.0, 2.0, 3.0],
}
PLOT_L = {
    "sg13_lv_nmos": [0.13, 0.2, 1.0],
    "sg13_lv_pmos": [0.13, 0.2, 1.0],
    "sg13_hv_nmos": [0.45, 0.7, 3.0],
    "sg13_hv_pmos": [0.4, 0.7, 3.0],
}
VDS_FRACTIONS = [0.5, 0.75, 1.0]  # of the supply: the book's 0.6, 0.9 and 1.2 V for a 1.2 V technology
RHO = 0.6
RHOS = np.linspace(0.2, 0.9, 15)
COLORS = ["tab:red", "tab:blue", "tab:green"]
LINESTYLES = ["-", "--", ":"]
# Appendix A.1.6; the tables of the HV devices exist for tt at 27 °C, ss at 125 °C and ff at -40 °C only
CORNERS = {
    "lv": [("ss", 27), ("tt", 27), ("ff", 27), ("ss", 125), ("ff", -40)],
    "hv": [("tt", 27), ("ss", 125), ("ff", -40)],
}
VDS_SWEEP = np.linspace(0.25, 1.0, 7)  # of the supply, for the derivatives with respect to VDS; 0.5 is the third point


def curves(mos, L, vds):
    """VGS, JD = ID/W (A/m, which is µA/µm) and gm/ID from the table, up to the supply."""
    keep = mos.VGS <= mos.vdd + 1e-9
    return mos.VGS[keep], mos.lookup("ID_W", L=L, VDS=vds)[keep], mos.lookup("GM_ID", L=L, VDS=vds)[keep]


def extract(mos, L, vds, rho=RHO):
    vgs, jd, g = curves(mos, L, vds)
    return xtract(vgs, jd, g, thermal_voltage(mos.TEMP), rho=rho)


def ekv_on(vgs, p, ut):
    """The extracted model's JD and gm/ID at given VGS (inverting VGS(q) by interpolation)."""
    c = ekv_curves(p["n"], p["vt"], p["i_s"], ut, np.logspace(-14, 4, 8000))
    return np.exp(np.interp(vgs, c["vgs"], np.log(c["id"]))), np.interp(vgs, c["vgs"], c["gm_id"])


JD_FLOOR = 1e-4  # µA/µm: below it the HV tables and the LV p-channel table show leakage, not the channel
GM_ID_POINTS = [15.0, 8.0, 5.0, 3.0]  # S/A: where the reconstruction is compared in moderate and strong inversion
GM_ID_STRONG_LIMIT = 3.0  # S/A: strong inversion is analysed down to here, as deeper than this is not designed in


def compare_curves(vgs, jd, g, p, ut):
    """The reconstruction against the table: largest differences (percent) in weak inversion (q < 0.2 of the
    model, above the leakage floor), signed differences of ID at the table's gm/ID = 15, 8, 5, 3 S/A, and theta, the
    mobility reduction relative to the model per volt of gate voltage beyond the reference point:
    1/r - 1 = theta (VGS - VGSo) with r = ID(table)/ID(model), fitted where gm/ID is 3 S/A or more."""
    jd_e, g_e = ekv_on(vgs, p, ut)
    q = 1.0 / (g_e * p["n"] * ut) - 1.0
    weak = (q < 0.2) & (jd >= JD_FLOOR)
    out = dict(weak_id=float(np.max(np.abs(100 * (jd_e / jd - 1))[weak])), weak_gm=float(np.max(np.abs(100 * (g_e / g - 1))[weak])))
    k = int(np.argmax(g))
    for x in GM_ID_POINTS:  # the table's gm/ID falls monotonically beyond its maximum
        v = float(np.interp(x, g[k:][::-1], vgs[k:][::-1]))
        out[f"d_{x:g}"] = float(100 * (np.exp(np.interp(v, vgs, np.log(jd_e)) - np.interp(v, vgs, np.log(jd))) - 1))
    strong = (vgs > p["vgs_o"]) & (g >= GM_ID_STRONG_LIMIT)
    x = vgs[strong] - p["vgs_o"]
    y = jd_e[strong] / jd[strong] - 1.0
    out["theta"] = float(np.sum(x * y) / np.sum(x * x)) if strong.sum() >= 3 else np.nan
    return out


def short(name):
    return name.replace("sg13_", "")


def main():
    rep = Report("2.3", "EKV parameter extraction for real transistors", pages="74-79, 399-413")
    rep.text(f"""
        Book: a 10 µm wide n-channel device of the 65 nm technology at L = 60, 100 and 500 nm and VDS = 0.6, 0.9 and 1.2 V (Figure 2.12) needs
        one set of EKV parameters per length and drain voltage, because DIBL and channel-length modulation make them depend on VDS and
        L. XTRACT extracts them from the table, with the second reference point at ρ = (gm/ID)o/M = {RHO} (moderate inversion; the book
        recommends 0.5 to 0.8). The reconstruction (Figures 2.13, 2.14) agrees with the table except in strong inversion, where the basic model
        has no mobility degradation, and for L = 60 nm in deep weak inversion. Appendix A.1.4 gives, for L = 60 nm, VDS = 0.6 V, VSB = 0:
        n = 1.4708, VT = 0.4973 V and JS = 7.52 µA/µm; for L = 100, 200 and 500 nm n = 1.2947, 1.2371 and 1.2599.
    """)
    rep.heading("Device choice")
    rep.text(f"""
        No device is chosen: the example compares a model with the tables. All four standard IHP devices (LV and HV, n and p) are
        taken, each at {len(TABLE_L['sg13_lv_nmos'])} lengths from its shortest to 2 or 3 µm and at three drain voltages, 50 %, 75 % and 100 %
        of the device's supply (0.6, 0.9, 1.2 V for LV and 1.65, 2.475, 3.3 V for HV). The comparison with ngspice is the comparison with the
        tables, which are ngspice data of the PSP models.
    """)

    rep.heading("Design")
    rep.text(f"""
        The extraction is Appendix 1's algorithm as in Example 2.2 (`xtract` in `ch2/_ekv.py`): n from the maximum of the table's gm/ID, a second point on the
        strong-inversion side of the maximum where gm/ID = {RHO}·M, qo = 1/ρ - 1, VT = VGSo - n·VPo, IS = IDo/io, at constant VDS and VSB = 0;
        UT is that of the table's temperature ({tech.device('sg13_lv_nmos').TEMP:.2f} K). The tables' currents are those of a reference device 40 µm wide
        in 20 fingers; JS = IS/W is the current density, which numerically in µA/µm equals the table's ID/W in A/m. Currents are plotted for
        W = {W_PLOT * 1e6:g} µm as in Figure 2.12 (1 µm in Figure 2.13b).
    """)

    results, rows_params, rows_diag, rows_vds, rows_rho, rows_deriv = {}, [], [], [], [], []
    for name in tech.STANDARD:
        mos = tech.device(name)
        ut = thermal_voltage(mos.TEMP)
        vds_set = [f * mos.vdd for f in VDS_FRACTIONS]
        for L in TABLE_L[name]:
            vgs, jd, g = curves(mos, L * 1e-6, vds_set[0])
            p = extract(mos, L * 1e-6, vds_set[0])
            c = compare_curves(vgs, jd, g, p, ut)
            results[(name, L)] = dict(p=p, **c)
            rows_params.append([short(name), L, p["n"], p["vt"], p["i_s"], p["i_s"] * W_PLOT * 1e6, p["gm_id_max"], p["vgs_o"]])
            vds_sweep = VDS_SWEEP * mos.vdd
            sweep = [curves(mos, L * 1e-6, v) for v in vds_sweep]
            y = xtract_vds(vds_sweep, sweep[0][0], [s_[1] for s_ in sweep], [s_[2] for s_ in sweep], ut)
            rows_deriv.append([short(name), L, *y[2, [0, 4, 5, 6, 7, 8, 9]]])
            results[(name, L)]["y"] = y[2]
            dibl = -y[2, 5] * 1e3  # mV/V, at 50 % of the supply
            results[(name, L)]["dibl"] = dibl
            rows_diag.append([short(name), L, dibl, c["theta"], c["weak_id"], c["weak_gm"]] + [c[f"d_{x:g}"] for x in GM_ID_POINTS])
        for L in PLOT_L[name]:
            for vds in vds_set:
                p = extract(mos, L * 1e-6, vds)
                rows_vds.append([short(name), L, vds, p["n"], p["vt"], p["i_s"]])
            vts, jss = [], []
            for rho in RHOS:
                p = extract(mos, L * 1e-6, vds_set[0], rho)
                vts.append(p["vt"])
                jss.append(p["i_s"])
            results[(name, L, "rho")] = (np.array(vts), np.array(jss))
            vts, jss = np.array(vts), np.array(jss)
            sel = RHOS >= 0.6 - 1e-9
            low = RHOS <= 0.5 + 1e-9
            rows_rho.append([short(name), L, (vts[sel].max() - vts[sel].min()) * 1e3, 100 * (jss[sel].max() / jss[sel].min() - 1),
                             (vts[low].max() - vts[low].min()) * 1e3, 100 * (jss[low].max() / jss[low].min() - 1)])

    rep.table(["Device", "L (µm)", "n", "VT (V)", "JS (µA/µm)", f"IS, W = {W_PLOT * 1e6:g} µm (µA)", "M = max gm/ID (S/A)", "VGSo (V)"], rows_params,
              caption=f"Extracted EKV parameters at VDS = half the supply, VSB = 0, ρ = {RHO} (VT referred to the source, as the book's).", digits=4)
    rep.table(["Device", "L (µm)", "VDS (V)", "n", "VT (V)", "JS (µA/µm)"], rows_vds,
              caption="Dependence on the drain voltage (50, 75 and 100 % of the supply) for the three lengths of the figures.")
    rep.text(f"""
        The book's XTRACT, called with a vector of drain voltages, also returns the first and second derivatives of n, VT and ln(JS) with respect
        to VDS (its y(5) to y(10)), the quantities that describe DIBL and channel-length modulation. `xtract_vds` ports them: the extraction is
        repeated at {len(VDS_SWEEP)} equally spaced drain voltages from {VDS_SWEEP[0] * 100:.0f} to {VDS_SWEEP[-1] * 100:.0f} % of the supply and the derivatives are taken along VDS
        (central differences). The table gives them at 50 % of the supply for the shortest of the tabulated lengths and for the others; −dVT/dVDS is the
        DIBL coefficient and d ln(JS)/dVDS the relative rise of the specific current with drain voltage.
    """)
    rep.table(["Device", "L (µm)", "VDS (V)", "dn/dVDS (1/V)", "dVT/dVDS (V/V)", "d ln(JS)/dVDS (1/V)", "d²n/dVDS² (1/V²)", "d²VT/dVDS² (V/V²)", "d² ln(JS)/dVDS² (1/V²)"],
              rows_deriv, caption="The derivatives y(5) to y(10) of the book's XTRACT at VDS = half the supply, VSB = 0, ρ = 0.6 "
                                  "(book, 65 nm, L = 60 nm, VDS = 0.6 V: −0.0088, −0.0829 and 0.2175 for the first derivatives).", digits=3)
    y_n, y_p = results[("sg13_lv_nmos", TABLE_L["sg13_lv_nmos"][0])]["y"], results[("sg13_lv_nmos", TABLE_L["sg13_lv_nmos"][-1])]["y"]
    rep.text(f"""
        For the shortest {short('sg13_lv_nmos')} the DIBL coefficient is {-y_n[5] * 1e3:.0f} mV/V (the book's 65 nm device at 60 nm: 83 mV/V) and falls to {-y_p[5] * 1e3:.0f} mV/V at
        {TABLE_L['sg13_lv_nmos'][-1]:g} µm; n falls by {-y_n[4]:.3f} per volt, against the book's 0.009. d ln(JS)/dVDS is {y_n[6]:.3f} 1/V here against the book's 0.22.
        At the HV devices dn/dVDS stays within ±{max(abs(v['y'][4]) for k, v in results.items() if len(k) == 2 and k[0].startswith('sg13_hv')):.4f} 1/V, so their parameters shift with VDS through VT and JS.
    """)

    # --- figures 2.12, 2.13 ---------------------------------------------------------------------
    fig, axes = figure(2, 2, size=(11, 8))
    for ax, name in zip(axes.flat, tech.STANDARD):
        mos = tech.device(name)
        ut = thermal_voltage(mos.TEMP)
        for color, L in zip(COLORS, PLOT_L[name]):
            for style, f in zip(LINESTYLES, VDS_FRACTIONS):
                vds = f * mos.vdd
                vgs, jd, _ = curves(mos, L * 1e-6, vds)
                p = extract(mos, L * 1e-6, vds)
                ax.semilogy(vgs, jd * W_PLOT, color=color, linestyle=style, linewidth=1.1,
                            label=f"L = {L:g} µm, VDS = {vds:g} V" if f in (VDS_FRACTIONS[0], VDS_FRACTIONS[-1]) else None)
                c = ekv_curves(p["n"], p["vt"], p["i_s"], ut, np.logspace(-3, 1.8, 24))
                ax.semilogy(c["vgs"], c["id"] * W_PLOT, "+", color="black", markersize=4, markeredgewidth=0.7)
        ax.semilogy([], [], "+", color="black", label="basic EKV")
        ax.set_xlim(0, mos.vdd)
        ax.set_ylim(1e-13, 1e-1)
        ax.set_title(short(name), fontsize=9)
        ax.set_xlabel("VGS (V)")
        ax.set_ylabel(f"ID (A), W = {W_PLOT * 1e6:g} µm")
        ax.legend(fontsize=6, loc="lower right", ncol=1)
    rep.figure(fig, "id_log", "Drain currents of the tables (lines; for each length VDS = 50, 75 and 100 % of the supply from bottom to top) and the EKV "
               "reconstruction (+), logarithmic scale: the book's Figures 2.12 and 2.13(a), for the four devices.")

    fig, axes = figure(2, 2, size=(11, 7))
    for ax, name in zip(axes.flat, tech.STANDARD):
        mos = tech.device(name)
        ut = thermal_voltage(mos.TEMP)
        L = PLOT_L[name][0]
        top = 0.0
        for color, f in zip(COLORS, VDS_FRACTIONS):
            vds = f * mos.vdd
            vgs, jd, _ = curves(mos, L * 1e-6, vds)
            p = extract(mos, L * 1e-6, vds)
            ax.plot(vgs, jd * 1e-6 * 1e3, color=color, linewidth=1.1, label=f"table, VDS = {vds:g} V")
            top = max(top, float(np.max(jd)) * 1e-6 * 1e3)
            c = ekv_curves(p["n"], p["vt"], p["i_s"], ut, np.logspace(-3, 1.9, 30))
            ax.plot(c["vgs"], c["id"] * 1e-6 * 1e3, "+", color=color, markersize=5)
            top = max(top, float(np.max(c["id"][c["vgs"] <= mos.vdd])) * 1e-6 * 1e3)
        ax.set_xlim(0, mos.vdd)
        ax.set_ylim(0, 1.1 * top)
        ax.set_title(f"{short(name)}, L = {L:g} µm", fontsize=9)
        ax.set_xlabel("VGS (V)")
        ax.set_ylabel("ID (mA), W = 1 µm")
        ax.legend(fontsize=7, loc="upper left")
    rep.figure(fig, "id_linear", "Linear scale, shortest length, W = 1 µm: table (lines) and EKV reconstruction (+); the book's Figure 2.13(b).")

    # --- figure 2.14: gm/ID ---------------------------------------------------------------------
    fig, axes = figure(4, 2, size=(10, 13))
    for (a1, a2), name in zip(axes, tech.STANDARD):
        mos = tech.device(name)
        ut = thermal_voltage(mos.TEMP)
        L = PLOT_L[name][1]
        jd_min = np.inf
        for color, f in zip(COLORS, VDS_FRACTIONS):
            vds = f * mos.vdd
            vgs, jd, g = curves(mos, L * 1e-6, vds)
            jd_min = min(jd_min, float(np.min(jd[jd > 0])))
            p = extract(mos, L * 1e-6, vds)
            c = ekv_curves(p["n"], p["vt"], p["i_s"], ut, np.logspace(-4, 2, 400))
            a1.plot(vgs, g, color=color, label=f"table, VDS = {vds:g} V")
            a1.plot(c["vgs"], c["gm_id"], "--", color="black", linewidth=0.8)
            a2.plot(np.log10(jd), g, color=color)
            a2.plot(np.log10(c["id"]), c["gm_id"], "--", color="black", linewidth=0.8)
        a1.set_xlim(0, mos.vdd)
        a1.set_ylim(0, 35)
        a2.set_xlim(np.floor(np.log10(jd_min)), 0)
        a2.set_ylim(0, 35)
        a1.set_title(f"{short(name)}, L = {L:g} µm", fontsize=9)
        a1.set_xlabel("VGS (V)")
        a2.set_xlabel("log10(JD (µA/µm))")
        a1.set_ylabel("gm/ID (S/A)")
        a2.set_ylabel("gm/ID (S/A)")
        a1.legend(fontsize=7)
    rep.figure(fig, "gm_id", "gm/ID of the tables (colours) and of the EKV model (dashed black) against VGS (left) and the current density (right): the book's Figure 2.14.")

    # --- error of ID (Figure A.1.3) -------------------------------------------------------------
    fig, axes = figure(2, 2, size=(11, 7))
    for ax, name in zip(axes.flat, tech.STANDARD):
        mos = tech.device(name)
        ut = thermal_voltage(mos.TEMP)
        for color, L in zip(COLORS, PLOT_L[name]):
            vds = VDS_FRACTIONS[0] * mos.vdd
            vgs, jd, _ = curves(mos, L * 1e-6, vds)
            p = extract(mos, L * 1e-6, vds)
            jd_e, _ = ekv_on(vgs, p, ut)
            ax.plot(vgs, 100 * (jd_e / jd - 1), color=color, label=f"L = {L:g} µm")
            ax.plot([p["vgs_o"]], [0], "o", mfc="none", color=color)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xlim(0, mos.vdd)
        ax.set_ylim(-40, 40)
        ax.set_title(f"{short(name)}, VDS = {VDS_FRACTIONS[0] * mos.vdd:g} V", fontsize=9)
        ax.set_xlabel("VGS (V)")
        ax.set_ylabel("EKV against table, ID (%)")
        ax.legend(fontsize=7)
    rep.figure(fig, "id_error", "Relative difference of the reconstructed and the tabulated drain current for three lengths (circles: reference points); the book's Figure A.1.3.")

    # --- VT and JS against rho (Figure A.1.4) ---------------------------------------------------
    fig, axes = figure(2, 4, size=(14, 6))
    for col, name in enumerate(tech.STANDARD):
        for color, L in zip(COLORS, PLOT_L[name]):
            vts, jss = results[(name, L, "rho")]
            axes[0, col].plot(RHOS, vts, color=color, label=f"L = {L:g} µm")
            axes[1, col].semilogy(RHOS, jss, color=color)
        axes[0, col].set_title(short(name), fontsize=9)
        axes[0, col].set_ylabel("VT (V)")
        axes[1, col].set_ylabel("JS (µA/µm)")
        axes[1, col].set_xlabel("ρ")
        axes[0, col].legend(fontsize=7)
    rep.figure(fig, "rho_sweep", "Extracted threshold voltage (top) and specific current density (bottom) against the reference ρ = (gm/ID)o/M: the book's Figure A.1.4.")
    rep.table(["Device", "L (µm)", "VT spread, ρ = 0.6 to 0.9 (mV)", "JS spread (%)", "VT spread, ρ = 0.2 to 0.5 (mV)", "JS spread (%)"], rows_rho,
              caption="How far the reference point moves the extracted VT and JS (the book: VT by a few mV and JS by less than 10 % for ρ between 0.6 and 0.9).")
    rep.text(f"""
        Between ρ = 0.6 and 0.9 VT moves by {min(r[2] for r in rows_rho):.0f} to {max(r[2] for r in rows_rho):.0f} mV and JS by {min(r[3] for r in rows_rho):.0f} to {max(r[3] for r in rows_rho):.0f} %,
        more than the book's few mV and 10 % for its 65 nm device; the spread is smallest for the long channels and the HV p-channel device, whose
        n varies least with VGS. Moving the reference into strong inversion (ρ from 0.2 to 0.5) moves VT by {min(r[4] for r in rows_rho):.0f} to {max(r[4] for r in rows_rho):.0f} mV,
        so ρ = 0.5 to 0.8 remains the better range, as the book recommends, and ρ = {RHO} is kept.
    """)

    # --- mobility degradation: table over model in strong inversion -----------------------------
    fig, axes = figure(2, 2, size=(11, 7))
    for ax, name in zip(axes.flat, tech.STANDARD):
        mos = tech.device(name)
        ut = thermal_voltage(mos.TEMP)
        for color, L in zip(COLORS, PLOT_L[name]):
            vds = VDS_FRACTIONS[0] * mos.vdd
            vgs, jd, _ = curves(mos, L * 1e-6, vds)
            p = extract(mos, L * 1e-6, vds)
            jd_e, g_e = ekv_on(vgs, p, ut)
            sel = vgs >= p["vgs_o"] - 0.1
            ax.plot(vgs[sel] - p["vt"], jd[sel] / jd_e[sel], color=color, label=f"L = {L:g} µm")
        ax.axhline(1, color="gray", linewidth=0.8)
        ax.set_xlim(-0.1, mos.vdd - 0.3)
        ax.set_ylim(0, 1.3)
        ax.set_title(short(name), fontsize=9)
        ax.set_xlabel("VGS - VT (V)")
        ax.set_ylabel("ID table / ID basic EKV")
        ax.legend(fontsize=7)
    rep.figure(fig, "strong_inversion", "Tabulated over modelled drain current beyond the reference point: the fall of this ratio is mobility degradation and, for the shortest lengths, velocity saturation, which the basic model leaves out.")

    # --- where and why they differ --------------------------------------------------------------
    rep.table(["Device", "L (µm)", "DIBL, -dVT/dVDS (mV/V)", "θ (1/V)", "weak: max abs dID (%)", "weak: max abs d(gm/ID) (%)"]
              + [f"dID at gm/ID = {x:g} (%)" for x in GM_ID_POINTS], rows_diag,
              caption=f"DIBL (−dVT/dVDS at 50 % of the supply, from the VDS sweep), the strong-inversion mobility reduction θ of the table relative to the model, the weak-inversion "
                      f"differences (q < 0.2 of the model, JD above {JD_FLOOR:g} µA/µm, where the tables show leakage below) and the signed difference of the "
                      f"reconstructed from the tabulated ID where the table's gm/ID is 15, 8, 5 and 3 S/A (VDS = half the supply; EKV above the table is positive).", digits=3)
    def r(name, L):
        return results[(name, L)]

    def point(key):
        return [abs(v[key]) for k, v in results.items() if len(k) == 2]

    rep.text(f"""
        Where the reconstruction is good and where not (ρ = {RHO}, VDS = half the supply, the {len(point('d_15'))} device and length combinations):
        at gm/ID = 15 S/A, in moderate inversion next to the reference point, the reconstructed ID is within {max(point('d_15')):.2f} % of the table for all of them;
        at 8 S/A within {max(point('d_8')):.1f} %; in weak inversion the reconstruction misses by {min(point('weak_id')):.0f} to {max(point('weak_id')):.0f} % in ID
        and by {min(point('weak_gm')):.1f} to {max(point('weak_gm')):.1f} % in gm/ID, because the table's n varies with VGS there and the model's does not (the book's
        explanation for the CSM too); in strong inversion the miss grows, to at most {max(point('d_5')):.0f} % at 5 S/A and {max(point('d_3')):.0f} % at 3 S/A,
        with a sign that depends on the device (a negative difference: the model is below the table). The mechanisms, with the evidence of the table:
    """)
    lv_n, lv_p, hv_n, hv_p = tech.STANDARD
    a, b = r(lv_p, TABLE_L[lv_p][-1]), r(lv_p, TABLE_L[lv_p][0])
    c, d = r(hv_n, TABLE_L[hv_n][-1]), r(hv_n, TABLE_L[hv_n][0])
    e, f = r(lv_n, TABLE_L[lv_n][-1]), r(lv_n, TABLE_L[lv_n][0])
    rep.bullets([
        f"Mobility degradation: the basic model has one IS, but the vertical field lowers the mobility as VGS rises. At the long length where short-channel effects are small "
        f"({short(lv_p)}, L = {TABLE_L[lv_p][-1]:g} µm, DIBL {a['dibl']:.1f} mV/V) the model is {a['d_15']:+.1f} %, {a['d_8']:+.1f} %, {a['d_5']:+.1f} % and {a['d_3']:+.1f} % off at "
        f"gm/ID = 15, 8, 5 and 3 S/A: the deviation grows steadily with the inversion level, in the direction of a missing mobility reduction (θ = {a['theta']:.2f} 1/V). "
        f"It is the same for the shortest {short(lv_p)}: {b['d_3']:+.1f} % at 3 S/A.",
        f"Velocity saturation and short-channel strong inversion: the {short(hv_n)} is the clearest case, its difference at 3 S/A going from {c['d_3']:+.1f} % at "
        f"{TABLE_L[hv_n][-1]:g} µm to {d['d_3']:+.1f} % at {TABLE_L[hv_n][0]:g} µm (θ from {c['theta']:.2f} to {d['theta']:.2f} 1/V): the short device's current grows less than quadratically with the overdrive "
        f"and the square law (2.25) overestimates it.",
        f"A competing effect in n: the model's strong-inversion current is proportional to 1/n (2.25) with the n of the subthreshold slope. n rises as L shrinks: "
        f"{short(lv_n)} {e['p']['n']:.3f} at {TABLE_L[lv_n][-1]:g} µm, {f['p']['n']:.3f} at {TABLE_L[lv_n][0]:g} µm, which alone lowers the model's strong-inversion current by "
        f"{100 * (1 - e['p']['n'] / f['p']['n']):.0f} % relative to the long device. In this device the table lies above the model at short L ({f['d_5']:+.1f} % at 5 S/A against {e['d_5']:+.1f} % at "
        f"{TABLE_L[lv_n][-1]:g} µm, a change of {f['d_5'] - e['d_5']:+.1f} points): the direction and size of that scaling, so here the n effect outweighs the velocity saturation.",
        f"DIBL: the extracted VT falls as VDS rises, by {f['dibl']:.0f} mV/V ({short(lv_n)}, {TABLE_L[lv_n][0]:g} µm), {r(lv_p, TABLE_L[lv_p][0])['dibl']:.0f} mV/V ({short(lv_p)}), "
        f"{d['dibl']:.0f} mV/V ({short(hv_n)}, {TABLE_L[hv_n][0]:g} µm) and {r(hv_p, TABLE_L[hv_p][0])['dibl']:.1f} mV/V ({short(hv_p)}, {TABLE_L[hv_p][0]:g} µm) at the shortest lengths, "
        f"against {e['dibl']:.0f}, {a['dibl']:.1f}, {c['dibl']:.1f} and {r(hv_p, TABLE_L[hv_p][-1])['dibl']:.2f} mV/V at the longest: "
        f"a set of parameters is valid only for the VDS it was extracted at (the VDS table above), as the book says; the weak-inversion branches of Figure 2.12 shift left as VDS grows at short L.",
        f"Weak inversion at short L: the table's gm/ID maximum M falls and n rises as L shrinks ({short(lv_n)}: M = {f['p']['gm_id_max']:.1f} S/A at {TABLE_L[lv_n][0]:g} µm, "
        f"{e['p']['gm_id_max']:.1f} S/A at {TABLE_L[lv_n][-1]:g} µm), reduced gate control that the book also finds below 100 nm (n = 1.47 at 60 nm). The gm/ID error in weak inversion rises "
        f"to {f['weak_gm']:.1f} % at the shortest length against {e['weak_gm']:.1f} % at the longest.",
    ])

    # --- corners (Appendix A.1.6) ---------------------------------------------------------------
    rows_corner = []
    for name in tech.STANDARD:
        for corner, temperature in CORNERS[tech.DEVICES[name][0]]:
            mos = tech.device(name, corner, temperature)
            ut = thermal_voltage(mos.TEMP)
            L = TABLE_L[name][0] * 1e-6
            p = extract(mos, L, mos.vdd / 2)
            beta = p["i_s"] * 1e-6 / (2 * p["n"] * ut ** 2) * 1e3  # mA/V^2 for W = 1 µm... per µm of width
            rows_corner.append([short(name), f"{corner}, {temperature} °C", mos.TEMP, p["n"], p["vt"], p["i_s"], beta])
    rep.table(["Device", "Corner", "T (K)", "n", "VT (V)", "JS (µA/µm)", "β = JS/(2nUT²) (mA/V², W = 1 µm)"], rows_corner,
              caption="Appendix A.1.6 for the IHP devices: slow, nominal and fast at 27 °C (LV only, the HV tables exist for three conditions), slow and hot, fast and cold, at the shortest length and VDS = half the supply.")
    nominal = {r[0]: r for r in rows_corner if r[1] == "tt, 27 °C"}
    slow = {r[0]: r for r in rows_corner if r[1] == "ss, 125 °C"}
    fast = {r[0]: r for r in rows_corner if r[1] == "ff, -40 °C"}
    rep.text(" ".join(
        f"{n}: VT {1e3 * (slow[n][4] - nominal[n][4]):+.0f} mV and β {100 * (slow[n][6] / nominal[n][6] - 1):+.0f} % in the slow and hot corner (ss, 125 °C), VT {1e3 * (fast[n][4] - nominal[n][4]):+.0f} mV and β {100 * (fast[n][6] / nominal[n][6] - 1):+.0f} % in the fast and cold one (ff, -40 °C)."
        for n in nominal
    ) + " Both include the temperature, the only pair of corners that all four devices have. As in the book's Table A.1.1, the slow side has the higher threshold and the smaller current factor.")

    rep.heading("Differences from the book")
    rep.text(f"""
        The book's device is a 65 nm n-channel transistor; the four IHP devices differ in what the tables hold: the shortest length is
        {TABLE_L['sg13_lv_nmos'][0]:g} µm for LV and {TABLE_L['sg13_hv_nmos'][0]:g} (n) and {TABLE_L['sg13_hv_pmos'][0]:g} µm (p) for HV, not 60 nm, so the figures use the shortest length, a length
        about 1.5 times it and a long one, and the drain voltages are 50, 75 and 100 % of each device's supply (the book's 0.6, 0.9 and 1.2 V). The numbers are not comparable
        with the 65 nm n-channel values, but the trends of Appendix 1 are: n rises as L shrinks, the slow corner has the higher VT and the smaller β,
        and the reconstruction fails in strong inversion. Two things are different: JS and VT depend more on ρ than the book's figures
        (see the ρ table), and the sign of the strong-inversion error is not always the book's overestimate: for the LV n-channel device at short L the model lies below the table,
        and for the HV p-channel device the error stays within {max(abs(v['d_3']) for k, v in results.items() if len(k) == 2 and k[0] == 'sg13_hv_pmos'):.0f} % at 3 S/A. The HV tables and the LV p-channel table end in leakage at the smallest currents (the current stops following the exponential), so the weak-inversion
        comparison stops at {JD_FLOOR:g} µA/µm; the book's 65 nm data have no such floor.
    """)

    n_lv = results[("sg13_lv_nmos", TABLE_L["sg13_lv_nmos"][0])]["p"]
    rep.value("lv_nmos_shortest_n", n_lv["n"])
    rep.value("lv_nmos_shortest_vt", n_lv["vt"], "V")
    rep.value("lv_nmos_shortest_js", n_lv["i_s"], "µA/µm")
    rep.summary(
        "EKV parameters n, VT, IS of the four IHP devices, reconstruction against the tables",
        f"n = {min(r['p']['n'] for r in results.values() if isinstance(r, dict)):.2f} to {max(r['p']['n'] for r in results.values() if isinstance(r, dict)):.2f}, "
        f"ID within {max(abs(v['d_15']) for k, v in results.items() if len(k) == 2):.2f} % at gm/ID = 15 S/A, up to "
        f"{max(abs(v['d_3']) for k, v in results.items() if len(k) == 2):.0f} % at 3 S/A (mobility degradation, velocity saturation, n at short L)",
        devices=list(tech.STANDARD),
    )
    rep.save()


if __name__ == "__main__":
    main()
