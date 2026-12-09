"""Example 2.2: EKV parameter extraction for the CSM device.

Book: extract n, VT and IS of the basic EKV model from the CSM characteristics of Figures 2.1 and 2.4
with the procedure of Figure 2.9 and reconstruct ID(VGS) and gm/ID (Figures 2.10, 2.11). The book finds
n = 1.18, (gm/ID)o = 3 S/A at VGSo = 1.212 V and IDo = 57.55 µA, qo = 9.90, VPo = 0.520 V, io = 107.8,
VT = 0.5988 V and IS = 0.5336 µA. The CSM is a physics model: no device choice, no ngspice run.
"""

import numpy as np

from _ekv import ChargeSheet, ekv_curves, gm_over_id, i_of_q, vp_of_q, xtract
from bookkit import Report, eng, figure

BOOK = dict(n=1.18, vgs_o=1.212, id_o=57.55e-6, q_o=9.90, vp_o=0.520, i_o=107.8, vt=0.5988, i_s=0.5336e-6)
GM_ID_REFERENCE = 3.0  # S/A, the book's second reference point, in strong inversion


def csm_characteristics(csm):
    vgs = np.linspace(0.0, 2.0, 2001)
    _, _, current = csm.currents(vgs)
    return vgs, current, gm_over_id(vgs, current)


def ekv_at(vgs_wanted, p, ut):
    """ID and gm/ID of the extracted EKV model at given VGS (q found by interpolation of the monotonic VGS(q))."""
    curves = ekv_curves(p["n"], p["vt"], p["i_s"], ut, np.logspace(-14, 3, 8000))
    log_id = np.interp(vgs_wanted, curves["vgs"], np.log(curves["id"]))
    gm_id = np.interp(vgs_wanted, curves["vgs"], curves["gm_id"])
    return np.exp(log_id), gm_id


def main():
    csm = ChargeSheet()
    ut = csm.ut
    rep = Report("2.2", "EKV parameter extraction for the CSM device", pages="59-72, 399-413")
    rep.text(f"""
        Book: the basic EKV model (2.14)-(2.21) has three parameters, n, VT and IS. Section 2.2.5 and Appendix 1
        extract them from the saturated ID(VGS) and gm/ID(VGS) of a transistor: n from the maximum M of gm/ID,
        a second point (gm/ID)o with its VGSo and IDo gives qo, VPo, VT and IS. Example 2.2 does it for the CSM
        device of Section 2.1 with (gm/ID)o = {GM_ID_REFERENCE:g} S/A and finds n = {BOOK['n']}, VGSo = {BOOK['vgs_o']} V, IDo = {eng(BOOK['id_o'], 'A')},
        qo = {BOOK['q_o']}, VPo = {BOOK['vp_o']} V, io = {BOOK['i_o']}, VT = {BOOK['vt']} V and IS = {eng(BOOK['i_s'], 'A')}.
    """)
    rep.heading("Device choice")
    rep.text("""
        None. The CSM is a device-independent physics model and the extraction is a numerical procedure on
        its curves: there is no device to choose and no ngspice run. Example 2.3 applies the same extraction
        to the four IHP devices.
    """)

    rep.heading("Design")
    rep.text("""
        The Matlab listing of XTRACT (book pages 403-409) is not in the text of the book, only its algorithm (A.1.1)-(A.1.8)
        on pages 400-402 (equations seen on the page images); `xtract` in `ch2/_ekv.py` ports that algorithm: n = 1/(M·UT) (A.1.5), the
        reference point on the strong-inversion side of the maximum, qo = M/(gm/ID)o - 1 (A.1.6),
        VPo = UT(2(qo-1) + ln qo) (A.1.2), VT = VGSo - n·VPo (A.1.7), io = qo² + qo (A.1.1) and IS = IDo/io (A.1.8).
        It runs on the CSM's ID and gm/ID of Example 2.1 (2001 points, VGS = 0 to 2 V).
        The book's XTRACT also returns the derivatives of n, VT and ln(IS) with respect to VDS (its y(5) to y(10), for DIBL
        and channel-length modulation); the CSM has a single drain voltage (saturation, no CLM) and this example
        does not use them. Example 2.3 does, with `xtract_vds`.
    """)
    vgs, current, gm_id = csm_characteristics(csm)
    p = xtract(vgs, current, gm_id, ut, gm_id_ref=GM_ID_REFERENCE)
    beta_book = BOOK["i_s"] / (2 * BOOK["n"] * ut ** 2 * csm.mu_cox)
    rep.compare([
        ("n = 1/(M·UT)", BOOK["n"], p["n"]),
        ("VGSo (V)", BOOK["vgs_o"], p["vgs_o"]),
        ("IDo (µA)", BOOK["id_o"] * 1e6, p["id_o"] * 1e6),
        ("qo", BOOK["q_o"], p["q_o"]),
        ("VPo (V)", BOOK["vp_o"], p["vp_o"]),
        ("io", BOOK["i_o"], p["i_o"]),
        ("VT (V)", BOOK["vt"], p["vt"]),
        ("IS (µA)", BOOK["i_s"] * 1e6, p["i_s"] * 1e6),
    ], labels=("Book", "This script"), caption=f"Example 2.2's extraction: (gm/ID)o = {GM_ID_REFERENCE:g} S/A, M = {p['gm_id_max']:.2f} S/A at VGS = {p['vgs_max']:.2f} V.")
    rep.text(f"""
        Everything agrees with the book within a few percent; the largest difference is in IS and IDo
        ({100 * (p['i_s'] / BOOK['i_s'] - 1):+.1f} %, {100 * (p['id_o'] / BOOK['id_o'] - 1):+.1f} %), which come from the exponentially sensitive VGSo (the
        book's 1.212 V against {p['vgs_o']:.3f} V). The book does not list its CSM constants (ni, εs, εox, T)
        and its W/L; W/L = 1 is what its IS requires (IS = 2nUT²µCox·W/L gives W/L = {beta_book:.2f} for the book's n and IS).
        The sensitivity to the constants:
    """)
    rows = []
    for label, kwargs in (("ni = 1.0e10 cm^-3", dict(ni_cm3=1.0e10)), ("ni = 1.45e10 cm^-3 (used)", dict()),
                          ("ni = 1.5e10 cm^-3", dict(ni_cm3=1.5e10)), ("εs = 11.9 ε0", dict(eps_si=11.9)),
                          ("T = 298.15 K", dict(temperature=298.15))):
        alt = ChargeSheet(**kwargs)
        v_a, i_a, g_a = csm_characteristics(alt)
        q = xtract(v_a, i_a, g_a, alt.ut, gm_id_ref=GM_ID_REFERENCE)
        rows.append([label, q["n"], q["vgs_o"], q["id_o"] * 1e6, q["vt"], q["i_s"] * 1e6])
    rep.table(["Constants", "n", "VGSo (V)", "IDo (µA)", "VT (V)", "IS (µA)"], rows + [["Book", BOOK["n"], BOOK["vgs_o"], BOOK["id_o"] * 1e6, BOOK["vt"], BOOK["i_s"] * 1e6]],
              caption="The extraction for other values of the constants the book does not give.")

    # reconstruction (Figures 2.10, 2.11)
    q_cross = np.logspace(-3, 1, 20)
    ekv_cross = ekv_curves(p["n"], p["vt"], p["i_s"], ut, q_cross)
    fig, ax = figure()
    ax.semilogy(vgs, current, color="black", label="CSM")
    ax.semilogy(ekv_cross["vgs"], ekv_cross["id"], "+", color="tab:red", label="basic EKV")
    ax.semilogy([p["vgs_o"]], [p["id_o"]], "o", mfc="none", color="black", label="reference point")
    ax.set_ylim(1e-15, 1e-3)
    ax.set_xlim(0, 2)
    ax.set_xlabel("VGS (V)")
    ax.set_ylabel("ID (A)")
    ax.legend(loc="lower right")
    rep.figure(fig, "id_reconstruction", "Drain current reconstructed from the extracted EKV parameters (crosses, q = 1e-3 ... 10) against the CSM current of Figure 2.1 (line); circle: second reference point.")
    fig, ax = figure()
    ax.plot(vgs, gm_id, color="black", label="CSM")
    ax.plot(ekv_cross["vgs"], ekv_cross["gm_id"], "+", color="tab:red", label="basic EKV")
    ax.plot([p["vgs_o"]], [GM_ID_REFERENCE], "o", mfc="none", color="black", label="reference point")
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 40)
    ax.set_xlabel("VGS (V)")
    ax.set_ylabel("gm/ID (S/A)")
    ax.legend(loc="upper right")
    rep.figure(fig, "gm_id_reconstruction", "Transconductance efficiency of the extracted EKV model (crosses) against the CSM of Figure 2.4 (line).")

    # errors by inversion level
    id_ekv, gm_ekv = ekv_at(vgs, p, ut)
    q_here = 1.0 / (gm_ekv * p["n"] * ut) - 1.0
    d_id = 100 * (id_ekv / current - 1)
    d_gm = 100 * (gm_ekv / gm_id - 1)
    p_default = xtract(vgs, current, gm_id, ut, rho=0.6)
    id_def, gm_def = ekv_at(vgs, p_default, ut)
    q_def = 1.0 / (gm_def * p_default["n"] * ut) - 1.0
    regions = [("weak inversion, q < 0.2", lambda q: q < 0.2), ("moderate, 0.2 to 5", lambda q: (q >= 0.2) & (q <= 5)), ("strong, q > 5", lambda q: q > 5)]
    rows = []
    for label, mask in regions:
        m1, m2 = mask(q_here), mask(q_def)
        rows.append([label, np.max(np.abs(d_id[m1])), np.max(np.abs(d_gm[m1])), np.max(np.abs(100 * (id_def / current - 1)[m2])),
                     np.max(np.abs(100 * (gm_def / gm_id - 1)[m2]))])
    rep.table(["Inversion level (of the EKV model)", f"max abs dID, (gm/ID)o = {GM_ID_REFERENCE:g} S/A (%)", "max abs d(gm/ID) (%)",
               "max abs dID, rho = 0.6 (%)", "max abs d(gm/ID) (%)"], rows,
              caption="Largest relative differences between the reconstructed and the CSM curves over VGS = 0 to 2 V, by region.")
    rep.text(f"""
        With the book's strong-inversion reference point the reconstruction follows the CSM to {rows[2][1]:.1f} % in ID in strong inversion
        and to {rows[1][1]:.0f} % in moderate inversion (gm/ID: {rows[2][2]:.1f} % and {rows[1][2]:.1f} %); in weak inversion it is off by up to {rows[0][1]:.0f} % in ID
        and {rows[0][2]:.1f} % in gm/ID, as the book says of Figure 2.11. The cause is the one the book gives: the CSM's gm/ID at VGS = 0 is
        {gm_id[0]:.1f} S/A, {100 * (1 - gm_id[0] / gm_id.max()):.1f} % below its maximum {gm_id.max():.1f} S/A, because n = 1 + γ/(2√ψS) (2.11) varies
        while the EKV model keeps it constant. The recommended default ρ = 0.6 (VGSo = {p_default['vgs_o']:.3f} V, VT = {p_default['vt']:.4f} V, IS = {eng(p_default['i_s'], 'A')})
        gives {rows[0][3]:.0f} % / {rows[1][3]:.1f} % / {rows[2][3]:.1f} % in ID for weak, moderate and strong inversion: a better fit up to
        moderate inversion and a worse one in strong inversion. Since the CSM has no mobility degradation, the strong-inversion
        difference is the basic model's own, set by the constant-n assumption.
    """)
    fig, ax = figure()
    ax.plot(vgs, d_id, label=f"(gm/ID)o = {GM_ID_REFERENCE:g} S/A (book)")
    ax.plot(vgs, 100 * (id_def / current - 1), label="ρ = 0.6 (default of XTRACT)")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlim(0, 2)
    ax.set_ylim(-30, 30)
    ax.set_xlabel("VGS (V)")
    ax.set_ylabel("EKV against CSM, ID difference (%)")
    ax.legend()
    rep.figure(fig, "id_error", "Relative difference of the reconstructed and the CSM drain current for two choices of the reference point (the book's Figure A.1.3 for the CSM).")

    # Figures 2.5 to 2.8: the basic EKV model itself
    q = np.logspace(-4, 2, 600)
    vp = vp_of_q(q, ut)
    i = i_of_q(q)
    fig, (a1, a2) = figure(2, 1, size=(6.4, 5.2))
    a1.semilogy(vp, i, color="black")
    a1.set_xlim(-0.3, 1.2)
    a1.set_ylabel("i")
    a2.plot(vp, np.gradient(np.log(i), vp), color="black")
    a2.axhline(1 / ut, color="gray", linestyle="--", linewidth=0.8)
    a2.set_xlim(-0.3, 1.2)
    a2.set_xlabel("VP (V)")
    a2.set_ylabel("d ln(i)/d VP (1/V)")
    rep.figure(fig, "ekv_universal_curve", "(a) Normalized drain current of the grounded-source saturated transistor against the pinch-off voltage; (b) its logarithmic derivative, 1/UT in weak inversion (dashed) and 1/(2UT) at q = 1.")
    n6, is6, vt6 = 1.3, 1e-6, 0.4  # the parameters of Figure 2.6
    e6 = ekv_curves(n6, vt6, is6, ut, np.logspace(-4, 2, 900))
    fig, ax = figure()
    ax.semilogy(e6["vgs"], is6 * e6["q"], color="tab:blue", label="diffusion (IS·q)")
    ax.semilogy(e6["vgs"], is6 * e6["q"] ** 2, color="black", label="drift (IS·q²)")
    ax.semilogy(e6["vgs"], e6["id"], "--", color="black", label="ID")
    ax.set_xlim(0, 1.2)
    ax.set_ylim(1e-14, 1e-3)
    ax.set_xlabel("VGS (V)")
    ax.set_ylabel("ID (A)")
    ax.legend(loc="lower right")
    rep.figure(fig, "ekv_drift_diffusion", "Basic EKV drain current with its drift and diffusion parts for n = 1.3, IS = 1 µA, VT = 0.4 V (the book's Figure 2.6).")
    vg = np.linspace(0, 1.2, 600)
    sq = is6 * ((vg - vt6) / (2 * n6 * ut)) ** 2 * (vg > vt6)
    expo = is6 * np.exp(2 - vt6 / (n6 * ut)) * np.exp(vg / (n6 * ut))
    fig, ax = figure()
    ax.semilogy(e6["vgs"], e6["id"], color="black", label="basic EKV")
    ax.semilogy(vg, np.where(sq > 0, sq, np.nan), color="tab:red", label="square law (2.25)")
    ax.semilogy(vg, expo, color="tab:blue", label="exponential (2.27)")
    for q_mark in (0.2, 5):
        vg_mark = n6 * float(vp_of_q(q_mark, ut)) + vt6
        ax.axvline(vg_mark, color="gray", linewidth=0.8, linestyle=":")
        ax.annotate(f"q = {q_mark:g}", (vg_mark, 2e-14), fontsize=8)
    ax.axvline(vt6, color="gray", linewidth=0.8)
    ax.set_xlim(0, 1.2)
    ax.set_ylim(1e-14, 1e-3)
    ax.set_xlabel("VGS (V)")
    ax.set_ylabel("ID (A)")
    ax.legend(loc="lower right")
    rep.figure(fig, "ekv_approximations", "Basic EKV model with its square-law and exponential approximations; dotted lines mark q = 0.2 and 5, the solid line VT (the book's Figure 2.7).")
    rho = 1.0 / (q + 1.0)
    vg_rho = n6 * vp + vt6
    fig, ax = figure()
    ax.plot(vg_rho, rho, color="black", linewidth=2, label="basic EKV")
    sq_rho = 2 / (vg - vt6)
    ax.plot(vg, np.where(vg > vt6, sq_rho * n6 * ut, np.nan), color="tab:red", label="square law (2.33)")
    ax.axhline(1, color="tab:blue", linestyle="--", label="exponential")
    ax.axvline(vt6, color="gray", linewidth=0.8, linestyle=":")
    for q_mark in (0.2, 0.5, 1, 2, 5):
        ax.plot([n6 * float(vp_of_q(q_mark, ut)) + vt6], [1 / (q_mark + 1)], "+", color="black")
        ax.annotate(f"q = {q_mark:g}", (n6 * float(vp_of_q(q_mark, ut)) + vt6 + 0.02, 1 / (q_mark + 1) + 0.03), fontsize=8)
    ax.set_xlim(0, 1.2)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("VG (V)")
    ax.set_ylabel("ρ = (gm/ID)/M")
    ax.legend(loc="upper right")
    rep.figure(fig, "ekv_rho", "Normalized transconductance efficiency of the basic EKV model (n = 1.3, VT = 0.4 V) with its square-law and exponential limits (the book's Figure 2.8).")

    rep.heading("Differences from the book")
    rep.text(f"""
        The extraction is the book's, ported from its description; the numbers agree to a few percent
        (table above). The remaining differences come from the CSM constants the book leaves out; they show
        in the sensitivity table. The parameters found for the default reference ρ = 0.6 are n = {p_default['n']:.3f}, VT = {p_default['vt']:.4f} V and IS = {eng(p_default['i_s'], 'A')};
        they differ from those of the strong-inversion point (VT {1e3 * (p_default['vt'] - p['vt']):+.1f} mV, IS {100 * (p_default['i_s'] / p['i_s'] - 1):+.1f} %), and
        Example 2.3 shows why ρ = 0.5 to 0.8 is the better choice for real devices.
    """)
    for key, unit in (("n", ""), ("vt", "V"), ("i_s", "A")):
        rep.value(key, p[key], unit)
    rep.summary(
        "EKV parameter extraction on the charge sheet model",
        f"n = {p['n']:.3f}, VT = {p['vt']:.4f} V, IS = {eng(p['i_s'], 'A')} (book: 1.18, 0.5988 V, 0.5336 µA)",
        devices=[],
    )
    rep.save()


if __name__ == "__main__":
    main()
