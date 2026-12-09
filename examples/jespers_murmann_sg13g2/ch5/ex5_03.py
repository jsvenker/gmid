"""Example 5.3: sizing the load capacitance of the LDO (Figures 5.15 to 5.18).

Book: for the regulator of Example 5.2, the load capacitance CL that puts one pole of the supply-to-output transfer function (5.14) on its significant zero
(5.15); compare the predicted transfer function with SPICE and look at +-20 % in the amplifier's output conductance gdsa. (65 nm: the poles become real at
CL = 140 nF; CL = 191 nF places one on the zero, the other pole is the cutoff, computed as 9.6 MHz; the SPICE corner is 8.67 MHz.)
"""

import numpy as np

import _ldo_circuit as lc
from bookkit import Report, eng, figure, spice, tech

CL_DECADES = 10.0 ** np.arange(-12, -5.9, 1.0)           # Figure 5.15: 1 pF to 1 uF
CL_FIG16 = (10e-15, 1e-12, 100e-12, 10e-9, 1e-6)          # Figure 5.16
GDSA_STEPS = (0.8, 1.0, 1.2)                              # Figure 5.18
F = np.logspace(3, 10.5, 600)
BOOK = dict(gm1=0.1, A1=4.78, cgs=0.770e-12, cgd=0.334e-12, gma=2e-3, gdsa=79.2e-6, cl_real=140e-9, cl_opt=191e-9, cutoff=9.6e6, corner_spice=8.67e6)
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:gray")


def percent(value, reference):
    return 100 * (value / reference - 1)


def db(x):
    return 20 * np.log10(np.abs(x))


def phase_deg(x):
    return np.degrees(np.unwrap(np.angle(x)))


def margin(f, loop):
    """Unity-gain frequency (Hz) and phase margin (degrees) of a loop gain given at frequencies f (positive real at DC)."""
    magnitude = np.abs(loop)
    below = np.nonzero(magnitude < 1)[0]
    if len(below) == 0 or below[0] == 0:
        return float("nan"), float("nan")
    i = below[0]
    x = np.interp(0.0, [np.log10(magnitude[i]), np.log10(magnitude[i - 1])], [np.log10(f[i]), np.log10(f[i - 1])])
    phase = np.unwrap(np.angle(loop, deg=True))
    return float(10 ** x), float(180 + np.interp(x, np.log10(f), phase))


def corner(f, h):
    """Frequency at which |h| has fallen 3 dB below its low-frequency value (the first crossing), by interpolation."""
    level = np.abs(h[0]) / np.sqrt(2)
    below = np.nonzero(np.abs(h) < level)[0]
    if len(below) == 0 or below[0] == 0:
        return float("nan")
    i = below[0]
    return float(10 ** np.interp(level, [np.abs(h[i]), np.abs(h[i - 1])], [np.log10(f[i]), np.log10(f[i - 1])]))


def main():
    nmos, pmos = tech.device("sg13_lv_nmos"), tech.device("sg13_lv_pmos")
    rep = Report("5.3", "Sizing the LDO's load capacitance", pages="261-265")
    l1 = lc.L1
    ser, amp = lc.sized(nmos, pmos)
    c0 = lc.coefficients(ser, amp, 0.0)
    z_exact, z_515 = lc.zero(c0)
    complex_range = lc.cl_complex_range(c0)
    cl_opt, _ = lc.cl_for_cancellation(c0)
    c_opt = lc.with_(c0, cl=cl_opt)
    p_rest = lc.remaining_pole(c_opt)

    # the same equations with the book's own numbers: a check of the implementation
    yl = lc.YL
    cb = dict(gm1=BOOK["gm1"], gds1=BOOK["gm1"] / BOOK["A1"] - yl, cgs=BOOK["cgs"], cgd=BOOK["cgd"], yl=yl, gma=BOOK["gma"], gdsa=BOOK["gdsa"], cl=0.0)
    cb_real = lc.cl_complex_range(cb)[1]
    cb_opt, zb = lc.cl_for_cancellation(cb)
    pb_rest = lc.remaining_pole(lc.with_(cb, cl=cb_opt))

    rep.text("""
        Book: with the regulator of Example 5.2 the supply-to-output transfer function (5.14) has two poles that depend on the load capacitance CL, and a significant zero (5.15) that
        does not. For a small CL the poles are real, for an intermediate CL they are a complex pair and the response peaks, and for a large CL they are real again. The book places the zero on one
        of the poles, which leaves a first-order roll-off set by the other: CL = 191 nF, where the poles became real at 140 nF, and a cutoff computed as 9.6 MHz, against 8.67 MHz in SPICE (Figure 5.18).
        A second part of the example moves the amplifier's output conductance gdsa by 20 % in each direction.
    """)

    # ---- device choice ---------------------------------------------------------------------------------------------------
    rep.heading("Device choice")
    variants = {}
    for label, kwargs in (("L1 = 0.13 µm, Ln = Lp = 0.5 µm (Example 5.2)", dict()), ("L1 = 0.2 µm, Ln = Lp = 0.5 µm", dict(l1=0.2e-6)),
                          ("L1 = 0.13 µm, Ln = Lp = 1 µm", dict(ln=1e-6, lp=1e-6)), ("L1 = 0.13 µm, Ln = Lp = 2 µm", dict(ln=2e-6, lp=2e-6))):
        s, a = lc.sized(nmos, pmos, **kwargs)
        c = lc.coefficients(s, a, 0.0)
        cl_v, z_v = lc.cl_for_cancellation(c)
        rng = lc.cl_complex_range(c)
        variants[label] = dict(ser=s, amp=a, cl=cl_v, z=z_v, real=rng[1] if rng else float("nan"), cut=lc.remaining_pole(lc.with_(c, cl=cl_v)), psr=a["PSR"], loop=a["loop"])
    names = list(variants)
    rows = {name: {"Loop gain": v["loop"], "PSR (5.11)": v["psr"], "Zero (MHz)": abs(v["z"]) / 2 / np.pi / 1e6, "CL for real poles (nF)": v["real"] * 1e9,
                   "CL for cancellation (nF)": v["cl"] * 1e9, "Cutoff (MHz)": abs(v["cut"]) / 2 / np.pi / 1e6} for name, v in variants.items()}
    smallest = min(variants, key=lambda n: variants[n]["cl"])
    for name in names[1:]:
        v, base = variants[name], variants[names[0]]
        rows[name]["verdict"] = f"{percent(v['cl'], base['cl']):+.0f} % capacitor, {percent(v['loop'], base['loop']):+.0f} % loop gain"
    rep.candidates(rows, names[0], caption=(
        "The regulator of Example 5.2 and its variants (the lengths of the series transistor and of the amplifier), each with the load capacitance that cancels its zero. "
        "All are LV devices: n-channel pair, p-channel mirror and series transistor, as the loop-gain criterion of Example 5.2 selected."))
    rep.text(f"""
        The devices are those of Example 5.2, the example's own premise. What this example adds is the capacitor, which is the largest part of the regulator's area, and the figure that decides here
        is the load capacitance needed for a flat response. {smallest.split(' (')[0]} needs the smallest ({variants[smallest]['cl'] * 1e9:.0f} nF){'' if smallest == names[0] else ', but at the loop gain listed'}.
        {'The design of Example 5.2 is that one.' if smallest == names[0] else 'The design of Example 5.2 needs ' + format(variants[names[0]]['cl'] * 1e9, '.0f') + ' nF.'} A longer pair length lowers gdsa and with it the zero (5.15), which moves the required CL up in proportion; the longer
        series transistor has larger capacitances Cgs1 and Cgd1 and a lower zero as well. The Example 5.2 design is kept.
    """)

    # ---- design: poles, zero and CL ---------------------------------------------------------------------------------------------
    rep.heading("Design")
    cl_sweep = np.logspace(-12, -6, 241)
    poles = np.array([lc.closed_loop_poles(lc.with_(c0, cl=cl)) for cl in cl_sweep])
    open_exact = np.array([np.roots(lc.denominator_open(lc.with_(c0, cl=cl))) for cl in cl_sweep])
    open_approx = np.array([lc.open_loop_poles(lc.with_(c0, cl=cl)) for cl in cl_sweep])
    fig, ax = figure(1, 2, size=(8.8, 3.8))
    ax[0].loglog(cl_sweep, np.abs(open_approx[:, 0]) / 2 / np.pi, "k-", label="dominant pole p1, equation (5.13)")
    ax[0].loglog(cl_sweep, np.abs(open_approx[:, 1]) / 2 / np.pi, "k--", label="non-dominant pole p2, equation (5.13)")
    for k in range(2):
        np.sort(np.abs(open_exact[:, k]) / 2 / np.pi)
    exact_sorted = np.sort(np.abs(open_exact.real), axis=1) / 2 / np.pi
    ax[0].loglog(cl_sweep[::12], exact_sorted[::12, 0], "o", mfc="none", mec="tab:red", ms=4, label="roots of the open-loop polynomial")
    ax[0].loglog(cl_sweep[::12], exact_sorted[::12, 1], "o", mfc="none", mec="tab:red", ms=4)
    ax[0].set_xlabel("CL (F)")
    ax[0].set_ylabel("Pole frequency |p|/2π (Hz)")
    ax[0].legend(fontsize=6.5, loc="upper left")
    for cl, color in zip(CL_DECADES, COLORS):
        ax[1].semilogx(F, db(lc.transfer_vref(lc.with_(c0, cl=cl), F)), "-", color=color, label=f"CL = {eng(cl, 'F', 3)}")
    ax[1].set_xlim(1e5, 1e10)
    ax[1].set_ylim(-50, 12)
    ax[1].set_xlabel("Frequency (Hz)")
    ax[1].set_ylabel("|vout/vref| (dB)")
    ax[1].legend(fontsize=6.5, loc="lower left")
    sims = {}

    def ac(kind, cl, gdsa_scale=1.0, tag=""):
        key = (kind, cl, gdsa_scale)
        if key not in sims:
            base = f"ex5_03_{tag or f'{kind}{len(sims)}'}"
            run = spice.run(f"{base}_{kind}", lc.deck(nmos, pmos, ser, amp, l1, kind, cl=cl, gdsa_scale=gdsa_scale, name=base))
            raw = run.raw(f"{base}_{kind}.raw")
            sims[key] = (raw["frequency"].real, raw["v(out)"])
        return sims[key]

    for cl, color in zip(CL_DECADES, COLORS):
        f_s, h_s = ac("ref", cl)
        ax[1].semilogx(f_s, db(h_s), "--", color=color, linewidth=0.8)
    rep.figure(fig, "poles", "(a) The two poles of the amplifier loop against the load capacitance, from equation (5.13) and from the roots of the loop's polynomial (the book's Figure 5.15a). "
               "(b) The closed-loop response vout/vref for CL from 1 pF to 1 µF in decades: the model of Figure 5.13(b) (solid) and ngspice (dashed) (cf. the book's Figure 5.15b).")
    rep.text(f"""
        The pole expressions (5.13) describe the loop gain's poles as the book says: the dominant pole sits near {abs(open_approx[np.argmin(np.abs(cl_sweep - 1e-12)), 0]) / 2 / np.pi / 1e6:.2f} MHz for a small CL
        (the time constant is set by the amplifier's output node, R1 = 1/gdsa = {1 / c0['gdsa'] / 1e3:.1f} kΩ driving Cgs1 plus the Miller-multiplied Cgd1) and
        falls once CL times R2 = 1/(YL + gds1) = {1 / (c0['yl'] + c0['gds1']):.1f} Ω takes over, while the non-dominant pole falls from a few GHz towards
        {abs(open_approx[-1, 1]) / 2 / np.pi / 1e6:.1f} MHz; the two approach each other near CL = {eng(cl_sweep[np.argmin(np.abs(open_approx[:, 0] / open_approx[:, 1] - 0.5))], 'F', 2)}, where the closed loop
        peaks. The right half-plane zero of the loop gain, gm1/Cgd1, is at {c0['gm1'] / c0['cgd'] / 2 / np.pi / 1e9:.0f} GHz.
    """)

    fig, ax = figure(2, 1, size=(6.6, 6.0), sharex=True)
    for cl, color in zip(CL_FIG16, COLORS):
        h = lc.transfer_vdd(lc.with_(c0, cl=cl), F)
        ax[0].semilogx(F, db(h), "-", color=color, label=f"CL = {eng(cl, 'F', 3)}")
        ax[1].semilogx(F, phase_deg(h), "-", color=color)
        f_s, h_s = ac("psr", cl)
        ax[0].semilogx(f_s, db(h_s), "--", color=color, linewidth=0.8)
        ax[1].semilogx(f_s, phase_deg(h_s), "--", color=color, linewidth=0.8)
    ax[0].set_xlim(1e4, 1e10)
    ax[0].set_ylim(-125, 5)
    ax[0].set_ylabel("|vout/vdd| (dB)")
    ax[1].set_ylabel("Phase of vout/vdd (°)")
    ax[1].set_xlabel("Frequency (Hz)")
    ax[0].legend(fontsize=7, loc="lower left")
    rep.figure(fig, "vdd_transfer", "Magnitude (a) and phase (b) of the supply-to-output transfer function (5.14) for five load capacitances: equation (5.14) with the sized circuit's elements (solid) "
               "and the transistor-level circuit in ngspice (dashed) (cf. the book's Figure 5.16).")

    n2, n1, n0 = lc.numerator_vdd(c0)
    rep.text(f"""
        At low frequency |vout/vdd| = N0/D0 = {n0 / lc.denominator(c0)[2]:.4g}, the reciprocal of PSR = {lc.denominator(c0)[2] / n0:.1f} ({db(n0 / lc.denominator(c0)[2]):.1f} dB).
        For the smallest CL the response rises to {db(lc.transfer_vdd(lc.with_(c0, cl=CL_FIG16[0]), np.array([1e9]))[0]):.1f} dB near 1 GHz, where the gate capacitances feed the supply through to VOUT; a large CL
        removes that rise and gives a monotonic roll-off, with a peak left at intermediate values.
    """)

    # the poles' locus and the cancellation
    fig, ax = figure(size=(6.2, 4.6))
    locus = poles / 2 / np.pi
    shown = np.abs(locus.real) < 1.4e8
    sc = None
    for k in range(2):
        ok = shown[:, k]
        sc = ax.scatter(locus[ok, k].real, locus[ok, k].imag, c=np.log10(cl_sweep[ok]), cmap="viridis", s=6)
    for k in range(2):
        ax.scatter(locus[:, k].real[shown[:, k]], -locus[:, k].imag[shown[:, k]], c=np.log10(cl_sweep[shown[:, k]]), cmap="viridis", s=6)
    ax.plot(z_exact / 2 / np.pi, 0, "o", mfc="none", mec="tab:red", ms=10, label="zero of (5.14), equation (5.15)")
    for cl, label, marker in ((complex_range[1], "poles become real", "s"), (cl_opt, "pole on the zero", "D")):
        p = lc.closed_loop_poles(lc.with_(c0, cl=cl)) / 2 / np.pi
        ax.plot(p.real, p.imag, marker, mfc="none", mec="k", ms=7, label=f"{label}: CL = {eng(cl, 'F', 3)}")
    ax.set_xlim(-1.4e8, 1e7)
    ax.set_xlabel("Real part (Hz)")
    ax.set_ylabel("Imaginary part (Hz)")
    ax.legend(fontsize=7, loc="upper left")
    fig.colorbar(sc, ax=ax, label="log10 (CL / F)")
    rep.figure(fig, "locus", "Where the two poles of (5.14) lie as CL is swept from 1 pF to 1 µF (colour), with the zero (circle) and the two special load capacitances marked; the poles are drawn "
               "up to 140 MHz from the origin (cf. the book's Figure 5.17).")
    rep.table(["Quantity", "This design (equations)", "Book's numbers in the same equations", "Book"],
              [["Zero |z|/2π (MHz), exact root and (5.15)", f"{abs(z_exact) / 2 / np.pi / 1e6:.4f}, {abs(z_515) / 2 / np.pi / 1e6:.4f}", f"{abs(zb) / 2 / np.pi / 1e6:.3f}", "about 2.7 (plot)"],
               ["CL where the poles become real (nF)", f"{complex_range[1] * 1e9:.1f}", f"{cb_real * 1e9:.1f}", f"{BOOK['cl_real'] * 1e9:.0f}"],
               ["CL with a pole on the zero (nF)", f"{cl_opt * 1e9:.1f}", f"{cb_opt * 1e9:.1f}", f"{BOOK['cl_opt'] * 1e9:.0f}"],
               ["Remaining pole = cutoff (MHz)", f"{abs(p_rest) / 2 / np.pi / 1e6:.2f}", f"{abs(pb_rest) / 2 / np.pi / 1e6:.2f}", f"{BOOK['cutoff'] / 1e6:g} (SPICE: {BOOK['corner_spice'] / 1e6:g})"],
               ["Complex poles between CL (pF, nF)", f"{complex_range[0] * 1e12:.1f}, {complex_range[1] * 1e9:.1f}", f"{lc.cl_complex_range(cb)[0] * 1e12:.1f}, {cb_real * 1e9:.1f}", "n/a"]],
              caption=("The load capacitance of Example 5.3 from (5.14) and (5.15). The third column runs the same code on the book's own numbers (gm1 = 100 mS, A1 = 4.78, Cgs1 = 0.770 pF, "
                       "Cgd1 = 0.334 pF, gma = 2 mS, gdsa = 79.2 µS) to check the equations."))
    rep.text(f"""
        The equations reproduce the book's load capacitances from the book's own numbers: {cb_real * 1e9:.0f} nF for real poles and {cb_opt * 1e9:.0f} nF for the cancellation. The remaining pole then comes out at
        {abs(pb_rest) / 2 / np.pi / 1e6:.2f} MHz, which is the figure the book gives for its SPICE corner, whereas the 9.6 MHz it quotes as the computed cutoff does not follow from (5.14) with these numbers.
        For this process the zero lies at {abs(z_exact) / 2 / np.pi / 1e6:.2f} MHz, the poles are a complex pair between {complex_range[0] * 1e12:.0f} pF and {complex_range[1] * 1e9:.0f} nF, and CL = {cl_opt * 1e9:.0f} nF puts
        one on the zero and leaves the other at {abs(p_rest) / 2 / np.pi / 1e6:.2f} MHz, the cutoff of the regulation transfer function.
    """)

    # ---- ngspice check -----------------------------------------------------------------------------------------------------
    rep.heading("ngspice check")
    fig, ax = figure(2, 1, size=(6.6, 5.6), sharex=True)
    h_sim_opt = {}
    styles = {0.8: (":", "gdsa -20 %"), 1.0: ("-", "gdsa nominal"), 1.2: ("-.", "gdsa +20 %")}
    for scale in GDSA_STEPS:
        c = lc.with_(c0, gdsa=c0["gdsa"] * scale, cl=cl_opt)
        h = lc.transfer_vdd(c, F)
        style, label = styles[scale]
        ax[0].semilogx(F, db(h), style, color="k", linewidth=1.1, label=f"Model, {label}")
        ax[1].semilogx(F, phase_deg(h), style, color="k", linewidth=1.1)
    for scale, color in zip(GDSA_STEPS, ("tab:blue", "tab:red", "tab:green")):
        f_s, h_s = ac("psr", cl_opt, scale, tag=f"opt{int(round(scale * 100))}")
        h_sim_opt[scale] = h_s
        ax[0].semilogx(f_s, db(h_s), "-", color=color, linewidth=1.0, alpha=0.8, label=f"ngspice, {styles[scale][1]}")
        ax[1].semilogx(f_s, phase_deg(h_s), "-", color=color, linewidth=1.0, alpha=0.8)
    ax[0].set_xlim(1e5, 1e8)
    ax[0].set_ylim(-60, -35)
    ax[1].set_ylim(-100, 20)
    ax[0].set_ylabel("|vout/vdd| (dB)")
    ax[1].set_ylabel("Phase of vout/vdd (°)")
    ax[1].set_xlabel("Frequency (Hz)")
    ax[0].legend(fontsize=7, loc="lower left")
    rep.figure(fig, "cl_opt", f"Supply-to-output transfer function at CL = {eng(cl_opt, 'F', 3)}: equation (5.14) with gdsa at its design value and 20 % below and above (black), and the circuit in ngspice "
               "(colour), where the same changes of gdsa are made by adding or subtracting a conductance at the amplifier's output node (cf. the book's Figure 5.18).")
    f_nom, h_nom = ac("psr", cl_opt, 1.0, tag="opt100")
    h_model = lc.transfer_vdd(c_opt, f_nom)
    cut_sim, cut_model = corner(f_nom, h_nom), corner(f_nom, h_model)
    psr_sim = 1 / abs(h_nom[0])
    psr_model = 1 / abs(h_model[0])
    peak = {scale: 20 * np.log10(np.max(np.abs(h)[(f_nom > 1e5) & (f_nom < 1e8)]) / np.abs(h[0])) for scale, h in h_sim_opt.items()}
    peak_model = {scale: 20 * np.log10(np.max(np.abs(lc.transfer_vdd(lc.with_(c0, gdsa=c0["gdsa"] * scale, cl=cl_opt), f_nom))[(f_nom > 1e5) & (f_nom < 1e8)])
                                       / np.abs(lc.transfer_vdd(lc.with_(c0, gdsa=c0["gdsa"] * scale, cl=cl_opt), f_nom[:1])[0])) for scale in GDSA_STEPS}
    level = {scale: db(h[0]) for scale, h in h_sim_opt.items()}
    level_model = {scale: db(lc.transfer_vdd(lc.with_(c0, gdsa=c0["gdsa"] * scale, cl=cl_opt), f_nom[:1])[0]) for scale in GDSA_STEPS}
    rep.compare([
        ("PSR at low frequency", psr_model, psr_sim),
        ("3 dB corner of vout/vdd (MHz)", cut_model / 1e6, cut_sim / 1e6),
        ("Remaining pole of (5.14) against the simulated corner (MHz)", abs(p_rest) / 2 / np.pi / 1e6, cut_sim / 1e6),
        ("Level at 100 kHz, gdsa -20 % (dB)", level_model[0.8], level[0.8]),
        ("Level at 100 kHz, gdsa +20 % (dB)", level_model[1.2], level[1.2]),
        ("Peak of |vout/vdd| over its low-frequency value, gdsa -20 % (ratio)", 10 ** (peak_model[0.8] / 20), 10 ** (peak[0.8] / 20)),
        ("Peak of |vout/vdd| over its low-frequency value, gdsa nominal (ratio)", 10 ** (peak_model[1.0] / 20), 10 ** (peak[1.0] / 20)),
        ("Peak of |vout/vdd| over its low-frequency value, gdsa +20 % (ratio)", 10 ** (peak_model[1.2] / 20), 10 ** (peak[1.2] / 20)),
    ], caption=f"The transfer function at CL = {eng(cl_opt, 'F', 3)}: equation (5.14) with the sized elements against ngspice.", digits=4)
    err = np.abs(h_nom / h_model - 1)
    band = (f_nom > 1e4) & (f_nom < 1e9)
    rep.text(f"""
        The model and ngspice agree within {100 * err[band].max():.1f} % in magnitude and phase over 10 kHz to 1 GHz. The simulated corner is {cut_sim / 1e6:.2f} MHz against the remaining pole at
        {abs(p_rest) / 2 / np.pi / 1e6:.2f} MHz of the equations ({percent(cut_sim, abs(p_rest) / 2 / np.pi):+.1f} %; the book finds 8.67 against 9.6 MHz). The changes of gdsa act as in the book: with
        gdsa {abs(1 - GDSA_STEPS[0]) * 100:.0f} % lower the low-frequency level drops by {level[1.0] - level[0.8]:.1f} dB (the loop gain rises) and a bump of {peak[0.8]:.1f} dB appears below the corner
        ({peak_model[0.8]:.1f} dB from the equations; the bump is the small difference of two nearly cancelling terms, so its size is the most sensitive quantity here); with it
        {abs(1 - GDSA_STEPS[2]) * 100:.0f} % higher the level rises by {level[1.2] - level[1.0]:.1f} dB and the response is monotonic (the highest point is {peak[1.2]:.2f} dB above the low-frequency level). The simulated change of gdsa is an extra conductance between
        the gate of M1 and VDD, which is where the model puts gdsa (the output conductance of the mirror transistor Mpb returns to the supply): an extra conductance to ground, tried first, moved the level by up to 10 dB
        against the model, because the gate of M1 then no longer follows the supply.
    """)

    # stability: the loop gain
    fig, ax = figure(2, 1, size=(6.6, 5.6), sharex=True)
    pm_rows = []
    stability_cl = (10e-15, 1e-12, 100e-12, 10e-9, cl_opt, 1e-6)
    for cl, color in zip(stability_cl, COLORS):
        f_s, h_s = ac("loop", cl)
        t_sim = -h_s
        t_model = lc.loop_gain(lc.with_(c0, cl=cl), f_s)
        ax[0].semilogx(f_s, db(t_sim), "-", color=color, label=f"CL = {eng(cl, 'F', 3)}")
        ax[0].semilogx(f_s, db(t_model), "--", color=color, linewidth=0.8)
        ax[1].semilogx(f_s, phase_deg(t_sim), "-", color=color)
        ax[1].semilogx(f_s, phase_deg(t_model), "--", color=color, linewidth=0.8)
        fu_s, pm_s = margin(f_s, t_sim)
        fu_m, pm_m = margin(f_s, t_model)
        pm_rows.append([eng(cl, "F", 3), f"{fu_m / 1e6:.2f}", f"{pm_m:.1f}", f"{fu_s / 1e6:.2f}", f"{pm_s:.1f}"])
    ax[0].axhline(0, color="gray", linewidth=0.7)
    ax[0].set_ylim(-60, 50)
    ax[0].set_xlim(1, 1e10)
    ax[0].set_ylabel("Loop gain (dB)")
    ax[1].set_ylabel("Phase (°)")
    ax[1].set_xlabel("Frequency (Hz)")
    ax[0].legend(fontsize=7, loc="upper right")
    rep.figure(fig, "loop", "Loop gain of the regulator against frequency for six load capacitances, measured by opening the loop at the gate of Mna in ngspice (solid) and from the model (dashed).")
    rep.table(["CL", "Unity-gain frequency, model (MHz)", "Phase margin, model (°)", "Unity-gain frequency, ngspice (MHz)", "Phase margin, ngspice (°)"], pm_rows,
              caption="Stability of the loop for the load capacitances of the figure; the load capacitance that cancels the zero is the sixth but one.", align="lrrrr")

    # load transient
    tran_cl = (1e-9, 10e-9, cl_opt)
    fig, ax = figure(size=(6.6, 3.6))
    tran_peaks = {}
    for cl, color in zip(tran_cl, ("tab:red", "tab:orange", "tab:blue")):
        run = spice.run(f"ex5_03_tran{int(round(cl * 1e12))}", lc.deck(nmos, pmos, ser, amp, l1, "custom", cl=cl, name="ex5_03", ix="PULSE(0 5m 1u 20n 20n 3u 10u)",
                                                                      analysis=["tran 2n 7u", f"write ex5_03_tran{int(round(cl * 1e12))}.raw v(out)"]))
        raw = run.raw(f"ex5_03_tran{int(round(cl * 1e12))}.raw")
        t, v = raw["time"].real, raw["v(out)"].real
        v0 = float(np.interp(0.9e-6, t, v))
        ax.plot(t * 1e6, (v - v0) * 1e3, "-", color=color, label=f"CL = {eng(cl, 'F', 3)}")
        window = (t > 1e-6) & (t < 4e-6)
        tran_peaks[cl] = (float(np.min(v[window]) - v0), float(np.interp(3.9e-6, t, v) - v0))
    ax.set_xlabel("Time (µs)")
    ax.set_ylabel("VOUT change (mV)")
    ax.legend(fontsize=7)
    rep.figure(fig, "transient", "Response of VOUT to a load step of 5 mA on top of the 10 mA, applied at 1 µs and removed at 4 µs (edges of 20 ns), for three load capacitances, in ngspice.")
    rep.text(f"""
        The load step shows the same behaviour in time. At CL = {eng(cl_opt, 'F', 3)} the output dips by {abs(tran_peaks[cl_opt][0]) * 1e3:.1f} mV and settles at {abs(tran_peaks[cl_opt][1]) * 1e3:.1f} mV below its
        starting value, which is the load regulation (5 mA times Rout = {amp['Rout_exact'] * 1e3:.0f} mΩ = {5e-3 * amp['Rout_exact'] * 1e3:.1f} mV); with a smaller capacitor the dip is deeper and the response rings.
    """)

    # ---- differences -----------------------------------------------------------------------------------------------------------
    rep.heading("Differences from the book")
    rep.text(f"""
        The method and the equations are the book's, and with the book's numbers they give its load capacitances. This design has a lower loop gain (Example 5.2: {amp['loop']:.0f} against 120), so the amplifier's
        output conductance gdsa and with it the zero are similar ({abs(z_exact) / 2 / np.pi / 1e6:.2f} MHz against about 2.8 MHz) but the PSR is {amp['PSR']:.0f} instead of 259 and the capacitor that cancels the zero is
        {cl_opt * 1e9:.0f} nF instead of 191 nF, with the poles real from {complex_range[1] * 1e9:.0f} nF instead of 140 nF and a cutoff of {abs(p_rest) / 2 / np.pi / 1e6:.1f} MHz. The simulated corner is
        {percent(cut_sim, abs(p_rest) / 2 / np.pi):+.0f} % from the remaining pole, a smaller gap than the book's, whose computed cutoff does not follow from its own equations as noted above. The simulation
        includes parasitics that the model of Figure 5.13(b) lacks, among them the drain junction of M1 to the supply, and still agrees within the percentages above. A capacitor of
        {cl_opt * 1e9:.0f} nF is far beyond an on-chip capacitor, as the book's 191 nF is; it would sit off chip.
    """)

    for key, value, unit in (("CL_opt", cl_opt, "F"), ("CL_real_poles", complex_range[1], "F"), ("zero", abs(z_exact) / 2 / np.pi, "Hz"), ("remaining_pole", abs(p_rest) / 2 / np.pi, "Hz"),
                             ("corner_ngspice", cut_sim, "Hz"), ("PSR_ngspice", psr_sim, ""), ("PSR_model", psr_model, "")):
        rep.value(key, value, unit)
    rep.value("devices", ["sg13_lv_pmos", "sg13_lv_nmos"])
    rep.summary(
        "LDO load capacitance for a flat supply-to-output response",
        f"CL = {eng(cl_opt, 'F', 3)} cancels the zero at {abs(z_exact) / 2 / np.pi / 1e6:.2f} MHz; cutoff {cut_sim / 1e6:.2f} MHz in ngspice ({abs(p_rest) / 2 / np.pi / 1e6:.2f} MHz from (5.14)), "
        f"PSR {psr_sim:.0f}; poles real above {eng(complex_range[1], 'F', 3)}",
        devices=["sg13_lv_pmos", "sg13_lv_nmos"])
    rep.save()


if __name__ == "__main__":
    main()
