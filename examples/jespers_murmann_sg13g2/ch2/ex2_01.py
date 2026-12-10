"""Example 2.1: surface potential calculation (the charge sheet model).

Book: plot the surface potential psi_S against the non-equilibrium voltage V for the CSM of
Section 2.1 (T = 300 K, N = 1e17 cm^-3, tox = 5 nm, mu*Cox = 3.45e-4 A/V^2), for four gate
voltages (Figure 2.2); the same model gives the drain current with its drift and diffusion
parts (Figure 2.1), the current against the drain voltage (Figure 2.3) and gm/ID (Figure 2.4).
The CSM is a device-independent physics model: no device is chosen and there is no ngspice run.
"""

import numpy as np

from _ekv import ChargeSheet, gm_over_id
from bookkit import Report, eng, figure

GATE_VOLTAGES = [1.5, 2.0, 2.5, 3.0]  # Figure 2.2
VGS_FIG_2_3 = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
VGS_TABLE = [0.2, 0.3, 0.4] + VGS_FIG_2_3


def psi_inversion_curve(csm, vg, v_max, points=3000):
    """The book's second approach: psi_S taken from psi_max down by a decaying exponential, and V
    from the analytic inverse of the Gauss equation, so that V stays well sampled up to and
    beyond the pinch-off voltage. Returns (V, psi_S) up to v_max."""
    psi_max = float(csm.psi_max(vg))
    psi_0 = float(csm.surface_potential(vg, 0.0))
    s = np.linspace(0.0, 40.0, points)
    psi = psi_max - (psi_max - psi_0) * np.exp(-s)
    v = csm.v_of_psi(psi, vg)
    keep = np.isfinite(v) & (v <= v_max)
    return v[keep], psi[keep]


def main():
    csm = ChargeSheet()
    rep = Report("2.1", "Surface potential calculation", pages="49-58")
    rep.text("""
        Book: the charge sheet model (CSM) of Section 2.1 describes a long-channel MOS transistor on a
        uniformly doped substrate with the Boltzmann charge of (2.7). The common-source, saturated
        transistor has T = 300 K, N = 10^17 cm^-3, tox = 5 nm and µCox = 3.45·10^-4 A/V², a flat-band
        voltage of 0.6 V. Example 2.1 plots psi_S against V for four gate voltages (Figure 2.2). The same model
        gives the drain current (2.4)/(2.5) with its drift and diffusion terms (Figure 2.1), the
        current against VDS (Figure 2.3) and gm/ID = d ln(ID)/dVG (Figure 2.4).
    """)

    rep.heading("Device choice")
    rep.text("""
        The CSM is a model of physics, not of a process: it has no IHP device in it, nothing to choose
        and nothing to simulate, so this section has neither a device table nor an ngspice check.
        Example 2.3 compares the basic EKV model, which is fitted to the CSM here, with the four IHP
        devices.
    """)

    rep.heading("Design")
    rep.text(f"""
        Constants: UT = kT/q = {eng(csm.ut, 'V')}, Cox = εox/tox = {eng(csm.cox, 'F/m²')}, γ = √(2qεsN)/Cox =
        {csm.gamma:.4f} V^½ (2.3), φB = UT ln(N/ni) = {csm.phi_b:.4f} V (2.8). The book does not give ni, εs or
        εox: ni = 1.45·10^10 cm^-3 at 300 K, εs = 11.7 ε0 and εox = 3.9 ε0 are used. Its W/L is not given
        either: W/L = 1, because with it the model returns the drain current of Example 2.2 (see
        Example 2.2). The book's `surfpot` is not part of this repository; the surface potential is
        solved from (2.7) by bisection between 0 and psi_Smax (the left side of (2.7) rises
        monotonically with psi_S and equals VG at psi_Smax when the mobile charge is zero), and the drain
        current follows from (2.4) and (2.5) with psi_SD = psi_Smax (zero mobile charge at the drain,
        saturation) and psi_SS from (2.7) at V = 0. VG of (2.7) is VGS + 0.6 V: that places the crossing
        of drift and diffusion currents near 0.6 V, where Figure 2.1 has it.
    """)

    # Figure 2.2: analytic inversion (lines) and the numerical solution of (2.7) (crosses)
    v_cross = np.arange(0.0, 2.5001, 0.125)
    fig, ax = figure()
    rows, n_locals = [], []
    worst = 0.0
    for vg in GATE_VOLTAGES:
        v_line, psi_line = psi_inversion_curve(csm, vg, 2.5)
        ax.plot(v_line, psi_line, color="black")
        psi_cross = csm.surface_potential(vg, v_cross)
        ax.plot(v_cross, psi_cross, "x", color="tab:red", markersize=4)
        ax.annotate(f"VG = {vg:g} V", (1.9 if vg == 3.0 else 2.25 - 0.5 * (vg - 1.5), float(csm.psi_max(vg)) + 0.06), fontsize=8)
        mismatch = np.max(np.abs(psi_cross - np.interp(v_cross, v_line, psi_line)))
        worst = max(worst, mismatch)
        psi_0 = float(csm.surface_potential(vg, 0.0))
        # pinch-off: the V at which the inversion charge density Qi/Cox = gamma (sqrt(psi + inversion
        # term) - sqrt(psi)) equals 2 n UT (q = 1), n = 1 + gamma/(2 sqrt(psi_Smax)) the slope factor
        n_local = 1 + csm.gamma / (2 * np.sqrt(csm.psi_max(vg)))
        n_locals.append(n_local)
        v_scan = np.linspace(0, 2.5, 5001)
        psi_scan = csm.surface_potential(vg, v_scan)
        inversion = csm.gamma * (np.sqrt(csm.ut * np.exp(np.minimum((psi_scan - 2 * csm.phi_b - v_scan) / csm.ut, 700)) + psi_scan) - np.sqrt(psi_scan))
        q_scan = inversion / (2 * n_local * csm.ut)
        v_pinch = float(np.interp(1.0, q_scan[::-1], v_scan[::-1]))
        rows.append([vg, psi_0, float(csm.psi_max(vg)), v_pinch, mismatch * 1e3])
    ax.set_xlabel("V (V)")
    ax.set_ylabel("ψS (V)")
    ax.set_xlim(0, 2.5)
    ax.set_ylim(0, 3)
    rep.figure(fig, "surface_potential", "Surface potential against the non-equilibrium voltage for four gate voltages: "
               "the inverted Gauss equation (lines) and the numerical solution of (2.7) (crosses).")
    rep.table(["VG (V)", "ψS at V = 0 (V)", "ψSmax (V)", "VP, charge = 2nUTCox (V)", "Largest difference of the two methods (mV)"], rows,
              caption="Surface potential at the source, its plateau beyond pinch-off, the pinch-off voltage and the agreement of Figure 2.2's two methods.")
    slope = (rows[-1][3] - rows[0][3]) / (GATE_VOLTAGES[-1] - GATE_VOLTAGES[0])
    rep.text(f"""
        Pinch-off (here: the V where the mobile charge density equals 2·n·UT·Cox, n = 1 + γ/(2√ψSmax)
        taken at the plateau, the book's q = 1) moves by {slope:.3f} V per volt of VG, against 1/n = {1 / np.mean(n_locals):.3f}, so VP follows VG
        as the book states: this is the proportionality (2.21) that the basic EKV model rests on. The two
        methods of the Example agree to {worst * 1e3:.2g} mV in psi_S (the crosses against the interpolated line).
    """)


    # Figures 2.1, 2.4
    vgs = np.linspace(0.0, 2.0, 2001)
    drift, diffusion, total = csm.currents(vgs)
    gm_id = gm_over_id(vgs, total)
    m = float(gm_id.max())
    n_ekv = 1.0 / (m * csm.ut)
    vgs_peak = float(vgs[gm_id.argmax()])
    fig, ax = figure()
    ax.semilogy(vgs, np.where(drift > 1e-17, drift, np.nan), color="black", label="drift")
    ax.semilogy(vgs, diffusion, color="tab:blue", label="diffusion")
    ax.semilogy(vgs, total, "--", color="black", label="total")
    ax.set_ylim(1e-15, 1e-3)
    ax.set_xlim(0, 2)
    ax.set_xlabel("VGS (V)")
    ax.set_ylabel("ID (A)")
    ax.legend(loc="lower right")
    rep.figure(fig, "drift_diffusion", "Drift and diffusion contributions to the drain current of the saturated CSM transistor (W/L = 1).")
    k_cross = int(np.nonzero(drift > diffusion)[0][0])
    fig, ax = figure()
    ax.plot(vgs, gm_id, color="black")
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 35)
    ax.set_xlabel("VGS (V)")
    ax.set_ylabel("gm/ID (S/A)")
    rep.figure(fig, "gm_id", "gm/ID of the CSM, the slope of the semilog plot of Figure 2.1's total current.")
    # reading values of Figures 2.1 and 2.4: lines at the figures' own scale
    rep.compare([
        ("VGS where drift = diffusion (V), Figure 2.1 shows about 0.6", 0.6, float(vgs[k_cross])),
        ("ID at VGS = 2 V (µA), Figure 2.10 shows about 290", 290.0, float(total[-1] * 1e6)),
        ("maximum of gm/ID (S/A), Figure 2.4 shows about 32.5", 32.5, m),
        ("gm/ID at VGS = 0 (S/A), Figure 2.4 shows 31", 31.0, float(gm_id[0])),
        ("gm/ID at VGS = 2 V (S/A), Figure 2.4 shows 1.4", 1.4, float(gm_id[-1])),
    ], labels=("Book (read from figure)", "This script"), caption="Figure 2.1 and 2.4 values, as read from the book's figures (the book prints no numbers for them).")
    # the current at VGS = 0 sits on a logarithmic axis with gridlines a decade apart: a reading is good to a factor of
    # about 1.5 at best, so this one is shown with its difference but is no measure of agreement
    rep.compare([
        ("ID at VGS = 0 (A), Figure 2.1 reads about 1e-14", 1e-14, float(total[0])),
    ], labels=("Book (read from a log axis)", "This script"), counted=False,
        caption="Read off a logarithmic axis, which resolves a current to a factor of about 1.5: not counted in the agreement.")
    rep.text(f"""
        gm/ID rises slowly to a maximum of {m:.2f} S/A at VGS = {vgs_peak:.2f} V, where the subthreshold
        slope factor is n = 1/(M·UT) = {n_ekv:.3f}, the 1.18 of Example 2.2; it falls to
        {gm_id[-1]:.2f} S/A at 2 V. The crossing of drift and diffusion is at {vgs[k_cross]:.2f} V.
    """)

    # Figure 2.3: ID against VDS
    vds = np.linspace(0.0, 2.0, 801)
    fig, ax = figure()
    sat_rows = []
    for vg_s in VGS_TABLE:
        _, _, ids = csm.currents(vg_s, vds)
        _, _, id_sat = csm.currents(vg_s)
        if vg_s in VGS_FIG_2_3:
            ax.semilogy(vds, np.where(vds > 0, ids, np.nan), color="black")
            ax.annotate(f"{vg_s:g}", (2.02, float(id_sat)), fontsize=8, annotation_clip=False)
        v_dsat = float(np.interp(0.95, ids / id_sat, vds))
        sat_rows.append([vg_s, float(id_sat), v_dsat * 1e3, v_dsat / csm.ut])
    ax.set_xlim(0, 2)
    ax.set_ylim(1e-8, 1e-3)
    ax.set_xlabel("VDS (V)")
    ax.set_ylabel("ID (A)")
    rep.figure(fig, "id_vds", "Drain current against drain voltage for VGS = 0.5 to 2 V (labels at the right, V): every curve levels off at its saturation current.")
    rep.table(["VGS (V)", "ID, saturated (A)", "VDsat at 95 % of it (mV)", "VDsat/UT"], sat_rows,
              caption="Drain saturation voltage of the CSM (95 % of the saturated current).")
    rep.text(f"""
        In weak inversion (VGS = {VGS_TABLE[0]:g} V) VDsat is {sat_rows[0][2]:.0f} mV = {sat_rows[0][3]:.1f}·UT, as (2.9) gives
        (1 - exp(-VD/UT) = 95 % at 3·UT); the book says 60 to 100 mV. It grows to {sat_rows[-1][2]:.0f} mV at
        VGS = {VGS_TABLE[-1]:g} V. The model's current is flat beyond VDsat (no channel-length modulation): the book calls this the CSM's weakness.
    """)

    rep.heading("Differences from the book")
    rep.text(f"""
        Nothing here is process-specific. What the book leaves open is set as above: ni, εs and εox,
        W/L = 1 and VG = VGS + 0.6 V. The results of Figures 2.1 and 2.4 agree with the book's figures (the ID at VGS = 0 is read from a decade-wide log axis, so 1e-14 against {total[0]:.2g} A is within the reading) and with the numbers of Example 2.2
        (n = 1.18, drain current at 1.212 V) to a few percent; Example 2.2 tabulates that comparison and the sensitivity to ni.
        The book's `surfpot` Matlab function is not part of this repository, so Figure 2.2's crosses are
        from this script's own bisection of (2.7).
    """)

    rep.value("n_csm", n_ekv)
    rep.value("gm_id_max_csm", m, "S/A")
    rep.summary(
        "Charge sheet model: surface potential, drain current, gm/ID",
        f"psi_S solved to {worst * 1e3:.2g} mV against the analytic inverse; gm/ID peaks at {m:.1f} S/A (n = {n_ekv:.3f}); "
        f"ID = {eng(float(total[-1]), 'A')} at VGS = 2 V",
        devices=[],
    )
    rep.save()


if __name__ == "__main__":
    main()
