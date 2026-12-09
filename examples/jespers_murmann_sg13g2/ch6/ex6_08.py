"""Example 6.8: sizing the two-stage OTA (Figures 6.29 to 6.32).

Book: complete the sizing of the Example 6.7 design point (Table 6.7) - the widths from the current densities,
Cn = Cgd1, CCadd = CC - Cgd2 and RZ = 1/gm2 - and validate the circuit against Table 6.6 in SPICE. (65 nm:
M1 = 48.4/0.15, M2 = 120.3/0.2, M3 = 32.3/0.2, M4 = 22.1/0.15 um, Cn = 17 fF, CCadd = 375 fF, RZ = 247 ohm;
loop gain 39.4 dB = 93, fu = 203.37 MHz, PM = 79.64 degrees, settling 4.24 ns to 0.1 %, noise 436.8 uV, 9 %
above the 400 uV target.)
"""

import math

import numpy as np

import _folded_cascode as fc
import _two_stage as ts
from bookkit import Report, eng, figure, load

BOOK = ts.BOOK
BLUE, ORANGE, GREEN, PURPLE = "#1f4e79", "#c55a11", "#548235", "#7030a0"
BIG_STEP = 0.5  # V differential input step of the large-signal check (a quarter of the supply per gate)


def from_67():
    """The design decisions of Example 6.7: the devices, the lengths and Cgs2/CC."""
    v = load("6.7")
    cfg = ts.configuration(v["polarity"]["value"], rf=tuple(v["rf_roles"]["value"]))
    L = {r: float(v["lengths"]["value"][r]) for r in ts.ROLES}
    return cfg, L, ts.Spec(), v


def label(cfg):
    return f"{'n' if cfg.n_input else 'p'}-input"


def sized(cfg, L, spec, rho, scale=1.0):
    """The optimized design point at the given lengths and Cgs2/CC, and its sizing (optionally scaled)."""
    opt = ts.optimize(cfg, spec, L, rho, L0_req=1.1 * spec.L0_min)
    return opt, ts.size(cfg, spec, opt, scale=scale)


def measure(cfg, L, spec, rho, tag, scale=1.0):
    """Size the design and run the four ngspice analyses: operating point, loop gain, step response and noise."""
    opt, d = sized(cfg, L, spec, rho, scale)
    op = ts.simulate_op(f"{tag}_op", d)
    lg = ts.simulate_loop_gain(f"{tag}_lg", d)
    st = ts.simulate_step(f"{tag}_step", d)
    settle = fc.settling_time(st["t"], st["vod"], ts.T_STEP, spec.ed)
    nz = ts.simulate_noise(f"{tag}_noise", d)
    return {"opt": opt, "d": d, "op": op, "lg": lg, "st": st, "settle": settle, "nz": nz,
            "vn": ts.noise_integral(nz["f"], nz["onoise"])}


def device_table(rep, d, caption):
    rows = []
    for r in ts.ROLES:
        x = d["devices"][r]
        rows.append([r, x["device"], x["L"] * 1e6, x["W"] * 1e6, x["ng"], x["ID"] * 1e6, x["gm_id"], x["VGS"]])
    rep.table(["Device", "Model", "L (µm)", "W (µm)", "Fingers", "ID (µA)", "gm/ID (S/A)", "VGS (V)"], rows, caption=caption, digits=3)


def compare_devices(rep, d, op, caption):
    """The lookups against the operating point of the sized devices."""
    vals = ts.device_values(d)
    rows = []
    for r in ts.ROLES:
        pref = f"m{r[1].lower()}a"
        v = vals[r]
        for key, name, factor in (("id", "ID", 1e6), ("gm", "gm", 1e3), ("gds", "gds", 1e6), ("vgs", "VGS", 1e3), ("vds", "VDS", 1e3),
                                  ("cgg", "Cgg", 1e15), ("cdd", "Cdd", 1e15)):
            rows.append([f"{name} of {r}", v[key] * factor, op.values.get(f"{pref}_{key}", math.nan) * factor])
    rep.compare(rows, caption=caption, digits=3)


def main():
    rep = Report("6.8", "Sizing the two-stage OTA", pages="376-381")
    cfg, L, spec, v67 = from_67()
    rho = float(v67["rho"]["value"])
    res = measure(cfg, L, spec, rho, "ex6_08")
    opt, d, lg, settle, nz, vn = res["opt"], res["d"], res["lg"], res["settle"], res["nz"], res["vn"]
    p = opt["point"]
    vals = ts.device_values(d)
    ss = ts.SmallSignal.of_design(d, vals)

    rep.text(f"""
    Example 6.7 leaves a design point: the devices, the four lengths, β/βmax = {p['beta_rel']:.2f}, CLtot/CC = {p['ratio']:.2f} and Cgs2/CC = {rho:.2f}.
    Sizing it is the step the book takes here: the widths follow from the current densities of the lookups at each device's gm/ID, length and bias,
    the neutralization capacitance is Cn = Cgd1, and the capacitance added in parallel to the gate-drain capacitance of M2 is CCadd = CC - Cgd2,
    since Cgd2 already is a Miller capacitance; RZ = 1/gm2. The circuit is then placed in the capacitive feedback network of Figure 6.1 with an ideal
    common-mode feedback and an ideal tail current source, as the book does, and checked against Table 6.6: loop gain, settling and noise.
    """)
    rep.text(f"""
    The book's 65 nm design (Figure 6.29) measures L0 = {BOOK['spice']['L0']:.0f} ({20 * math.log10(BOOK['spice']['L0']):.2f} dB), fu = {BOOK['spice']['fu'] / 1e6:.2f} MHz,
    PM = {BOOK['spice']['pm']:.2f}°, a settling time of {BOOK['spice']['ts'] * 1e9:.2f} ns and {BOOK['spice']['noise'] * 1e6:.1f} µV of noise, {100 * (BOOK['spice']['noise'] / 400e-6 - 1):.0f} %
    above the target.
    """)

    rep.heading("Design")
    device_table(rep, d, "The sized devices of Example 6.7's design point (before the noise scaling).")
    rep.table(["Component", "Value"], [
        ["CC", eng(d["Cc"], "F")], ["Cgd2 of M2", eng(d["Cgd2"], "F")], ["CCadd = CC - Cgd2", eng(d["CCadd"], "F")],
        ["Cn = Cgd1", eng(d["Cn"], "F")], ["RZ = 1/gm2", eng(d["RZ"], "Ω")], ["CS", eng(d["CS"], "F")], ["CF", eng(d["CF"], "F")],
        ["CL", eng(d["CL"], "F")], ["CLtot", eng(d["CLtot"], "F")], ["β (6.60)", f"{d['beta']:.4f}"],
        ["tail current 2 ID1 per half circuit", eng(2 * d["ID1"], "A")],
        ["supply current (two half circuits)", eng(2 * (d["ID1"] + d["ID2"]), "A")],
    ], caption="The passive components and the currents of the sized circuit.", align="lr")

    # --- ngspice: operating point
    rep.heading("ngspice check")
    op = res["op"]
    lv = ts.dc_levels(d)
    rep.table(["Node or quantity", "Lookup", "ngspice"], [
        ["V(outa), V(outb) (V)", f"{lv['vout']:.4f}", f"{op.values['v(outa)']:.4f}, {op.values['v(outb)']:.4f}"],
        ["V(o1a), V(o1b) (V)", f"{lv['vo1']:.4f}", f"{op.values['v(o1a)']:.4f}, {op.values['v(o1b)']:.4f}"],
        ["V(tail) (V)", f"{lv['vs']:.4f}", f"{op.values['v(tail)']:.4f}"],
        ["V(ga), V(vb1) (V)", f"{lv['vg1']:.4f}, {lv['vb1']:.4f}", f"{op.values['v(ga)']:.4f}, {op.values['v(vb1)']:.4f}"],
        ["supply current i(vdd) (µA)", f"{2 * (d['ID1'] + d['ID2']) * 1e6:.1f}", f"{-op.values['i(vdd)'] * 1e6:.1f}"],
    ], caption="The DC solution of the sized circuit in ngspice against the voltages the lookups assumed; the common-mode feedback holds the outputs at VDD/2.", align="lrr")
    compare_devices(rep, d, op, "The operating point of every device in ngspice against the lookup tables at the same gm/ID, length and bias.")

    # --- loop gain
    be = ts.book_equations(d, vals)
    f = np.logspace(4, 11.5, 900)
    t_model = ss.loop(f)
    fu_m, pm_m = fc.unity_crossing(f, t_model)
    rep.compare([
        ["L0 (6.61)", be["L0"], lg["T0"]],
        ["fu1 (6.67) (MHz)", be["fu1"] / 1e6, lg["fu"] / 1e6],
        ["phase margin (from (6.68), (6.69)) (°)", be["pm"], lg["pm"]],
    ], caption="The design equations at the sized devices against the loop gain of ngspice; the step response and the noise follow below.")
    fig, axes = figure(2, 1, size=(6.6, 5.6), constrained_layout=True)
    axes[0].semilogx(lg["f"], 20 * np.log10(np.abs(lg["T"])), color=BLUE, linewidth=1.2, label="ngspice")
    axes[0].semilogx(f, 20 * np.log10(np.abs(t_model)), "--", color=ORANGE, linewidth=1.0, label="model")
    axes[0].axhline(0, color="gray", linewidth=0.8)
    axes[0].axvline(lg["fu"], color=ORANGE, linewidth=0.8, linestyle=":")
    axes[0].set_ylabel(r"$|T|$ (dB)")
    axes[1].semilogx(lg["f"], np.unwrap(np.angle(lg["T"])) * 180 / np.pi, color=BLUE, linewidth=1.2)
    axes[1].semilogx(f, np.unwrap(np.angle(t_model)) * 180 / np.pi, "--", color=ORANGE, linewidth=1.0)
    axes[1].axvline(lg["fu"], color=ORANGE, linewidth=0.8, linestyle=":")
    axes[1].set_ylabel("Phase of T (°)")
    for ax in axes:
        ax.set_xlabel("Frequency (Hz)")
    axes[0].legend(fontsize=8)
    rep.figure(fig, "fig6_30", f"Cf. the book's Figure 6.30: magnitude and phase of the loop gain of the sized circuit in its feedback network, measured by double injection; the dotted line is "
               f"the unity-gain frequency of {lg['fu'] / 1e6:.2f} MHz, where the phase margin is {lg['pm']:.1f}°. The dashed line is the small-signal model of the sized devices.")

    # --- step response
    vstep = 10e-3
    expect = 2 * vstep * lg["T0"] / (1 + lg["T0"])
    t_ns = np.linspace(0, 15, 3001)
    y_model = ss.step(t_ns, vstep)
    err_model = np.abs(1 - y_model / y_model[-1])
    ts_model = float(t_ns[np.nonzero(err_model > spec.ed)[0][-1] + 1]) * 1e-9
    wu1 = 2 * math.pi * be["fu1"]
    ts_two_pole = fc.settling_two_pole(be["fp2"] / be["fu1"], spec.ed) / wu1
    rep.compare([
        ["settling to 0.1 % (ns): two poles, fp2 and fu1 from (6.67), (6.68)", ts_two_pole * 1e9, settle["ts"] * 1e9],
        ["settling to 0.1 % (ns): small-signal model of the sized devices", ts_model * 1e9, settle["ts"] * 1e9],
        ["final differential output (mV)", expect * 1e3, settle["final"] * 1e3],
    ], caption=f"The step response of a {vstep * 1e3:.0f} mV differential input step: the settling time against the two-pole prediction from the design equations and against the model of the sized circuit "
               "(both measured from the start of the step), and the final value, G v_sd T0/(1 + T0). The requirement is " + f"{spec.ts * 1e9:.0f} ns; the first-order rule (6.11) at fu1 gives {be['ts'] * 1e9:.1f} ns.")
    poles = ss.loop_poles()
    rep.text(f"""
    The requirement is {spec.ts * 1e9:.0f} ns. The first-order rule (6.11) gives {be['ts'] * 1e9:.1f} ns at fu1, the two-pole response of the design equations {ts_two_pole * 1e9:.2f} ns, the small-signal model of the
    sized devices {ts_model * 1e9:.2f} ns, and ngspice {settle['ts'] * 1e9:.2f} ns: the design settles faster than the rule predicts, as the book's does (4.24 ns). The two-pole figure is {100 * (ts_two_pole / settle['ts'] - 1):.0f} % too slow because (6.68)
    puts the second pole at {be['fp2'] / 1e6:.0f} MHz, where the loop gain of the model has it at {poles[1] / 1e6:.0f} MHz (the dominant pole is at {poles[0] / 1e6:.1f} MHz and the third at {poles[2] / 1e6:.0f} MHz, against (6.69)'s {be['fp3'] / 1e6:.0f} MHz).
    """)
    fig, axes = figure(2, 1, size=(6.6, 5.6), constrained_layout=True)
    axes[0].plot(res["st"]["t"] * 1e9, res["st"]["vod"] * 1e3, color=BLUE)
    axes[0].set_ylabel(r"$v_{od}$ (mV)")
    axes[1].semilogy(res["st"]["t"] * 1e9, np.abs(settle["err"]), color=BLUE)
    axes[1].axhline(spec.ed, color="gray", linewidth=0.8, linestyle=":")
    axes[1].axvline(settle["t_cross"] * 1e9, color=ORANGE, linewidth=0.8, linestyle="--")
    axes[1].set_ylim(1e-5, 3)
    axes[1].set_ylabel(r"$|1 - v_{od}/v_{od,final}|$")
    for ax in axes:
        ax.set_xlabel("Time (ns)")
    rep.figure(fig, "fig6_31", f"Cf. the book's Figure 6.31: the step response in ngspice (top) and its dynamic settling error (bottom); the settling time to 0.1 % is "
               f"{settle['ts'] * 1e9:.2f} ns from the mid-point of the step. The small dip at the edge is the feedthrough through the compensation network.")

    # --- noise
    vn_model = ts.noise_estimate(d, vals)
    model_density = ss.noise_density(nz["f"], flicker=True)
    rep.compare([
        ["integrated output noise (µV): (6.70), thermal noise of the four devices", be["vn"] * 1e6, vn * 1e6],
        ["integrated output noise (µV): small-signal model with flicker noise and RZ", vn_model * 1e6, vn * 1e6],
    ], caption=f"The differential output noise integrated from 1 MHz on: the two predictions against ngspice; the target is {spec.vod_noise * 1e6:.0f} µV.")
    run_int = fc.integrate_noise(nz["f"], nz["onoise"])[1]
    keep = nz["f"] >= 1e6
    fig, axes = figure(2, 1, size=(6.6, 5.6), constrained_layout=True)
    axes[0].loglog(nz["f"], nz["onoise"] * 1e9, color=BLUE, linewidth=1.0, label="ngspice")
    axes[0].loglog(nz["f"], model_density * 1e9, "--", color=ORANGE, linewidth=1.0, label="model")
    axes[0].set_ylabel(r"Output noise (nV/$\sqrt{Hz}$)")
    axes[0].legend(fontsize=8)
    axes[1].semilogx(nz["f"][keep], run_int * 1e6, color=BLUE, linewidth=1.2)
    axes[1].axhline(400, color="gray", linewidth=0.8, linestyle=":")
    axes[1].set_ylabel("Running integral (µV)")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlabel("Frequency (Hz)")
    rep.figure(fig, "fig6_32", "Cf. the book's Figure 6.32: the output noise spectrum of the sized circuit (top) and its running integral from 1 MHz (bottom); the dotted line is the "
               "400 µV target. The model's spectrum, from the tables' thermal and flicker noise and the thermal noise of RZ, is dashed.")

    # --- the noise scaling
    scale = (vn / spec.vod_noise) ** 2
    res2 = measure(cfg, L, spec, rho, "ex6_08_scaled", scale=scale)
    d2, lg2, settle2, vn2 = res2["d"], res2["lg"], res2["settle"], res2["vn"]
    def band_power(density, lo):
        sel = nz["f"] >= lo
        return float(np.sum(0.5 * (density[sel][1:] ** 2 + density[sel][:-1] ** 2) * np.diff(nz["f"][sel])))
    excess = band_power(nz["onoise"], 1e6) - band_power(model_density, 1e6)
    share_1g = (band_power(nz["onoise"], 1e9) - band_power(model_density, 1e9)) / excess
    share_10g = (band_power(nz["onoise"], 1e10) - band_power(model_density, 1e10)) / excess
    low = (nz["f"] >= 1e6) & (nz["f"] <= 1e8)
    low_dev = float(np.max(np.abs(nz["onoise"][low] / model_density[low] - 1)))
    ratio_at = lambda fx: float(np.interp(math.log10(fx), np.log10(nz["f"]), nz["onoise"] / model_density))
    rep.text(f"""
    The noise is {vn * 1e6:.0f} µV in ngspice, {100 * (vn / spec.vod_noise - 1):.0f} % above the target (the book: {100 * (BOOK['spice']['noise'] / 400e-6 - 1):.0f} %). Two sources that (6.70) leaves out explain most of it, the flicker noise
    of the devices and the thermal noise of RZ: the small-signal model that includes them gives {vn_model * 1e6:.0f} µV. The remaining {100 * (vn / vn_model - 1):.1f} % is a high-frequency excess. Below 100 MHz ngspice and the model agree within
    {100 * low_dev:.1f} % in noise density, whereas at 10 GHz ngspice has {ratio_at(1e10):.2f} times the model's density and at 100 GHz {ratio_at(1e11):.2f} times, so that {100 * share_1g:.0f} % of the difference in noise power lies above 1 GHz and
    {100 * share_10g:.0f} % above 10 GHz, where the circuit has no gain left; the tables hold the drain-current noise of the channel only, which the model uses. The book's
    remedy is to scale all components, currents and widths together, here by {scale:.3f}: the noise power falls by that factor, the frequency response does not move. The scaled circuit
    has {d2['devices']['M1']['ID'] * 1e6:.0f} µA in M1 and {d2['devices']['M2']['ID'] * 1e6:.0f} µA in M2 per half circuit ({2 * (d2['ID1'] + d2['ID2']) * 1e6:.0f} µA from the supply) and simulates
    {vn2 * 1e6:.0f} µV of noise, L0 = {lg2['T0']:.0f}, fu = {lg2['fu'] / 1e6:.1f} MHz, PM = {lg2['pm']:.1f}° and a settling time of {settle2['ts'] * 1e9:.2f} ns.
    """)
    device_table(rep, d2, f"The final devices, scaled by {scale:.3f} from those of Example 6.7 to meet the noise target.")
    rep.table(["Specification", "Target", "Final circuit (ngspice)"], [
        ["low-frequency loop gain L0", f"> {spec.L0_min:.0f}", f"{lg2['T0']:.0f}"],
        ["unity-gain frequency (MHz)", f"about {spec.fu1 / 1e6:.0f}", f"{lg2['fu'] / 1e6:.1f}"],
        ["phase margin (°)", "about 80", f"{lg2['pm']:.1f}"],
        ["settling to 0.1 % (ns)", f"< {spec.ts * 1e9:.0f}", f"{settle2['ts'] * 1e9:.2f}"],
        ["integrated output noise, 1 MHz on (µV)", f"< {spec.vod_noise * 1e6:.0f}", f"{vn2 * 1e6:.0f}"],
        ["supply current (µA)", "minimum", f"{2 * (d2['ID1'] + d2['ID2']) * 1e6:.0f}"],
    ], caption="Cf. Table 6.6: the specification against the final circuit in ngspice.", align="lrr")

    # --- large-signal step and (6.73)
    big = ts.simulate_step("ex6_08_step_big", d2, step=ts.step_drive(BIG_STEP, t_rise=100e-12), t_stop=20e-9)
    opt_slew = ts.optimize(cfg, spec, L, rho, L0_req=1.1 * spec.L0_min, slew=True)
    d_slew = ts.size(cfg, spec, opt_slew, scale=scale)
    big_slew = ts.simulate_step("ex6_08_step_big_slew", d_slew, step=ts.step_drive(BIG_STEP, t_rise=100e-12), t_stop=20e-9)
    drift = float(np.max(np.abs(big["vcm"] - big["vcm"][0])))
    drift_slew = float(np.max(np.abs(big_slew["vcm"] - big_slew["vcm"][0])))
    mid = int(np.argmin(np.abs(big["t"] - 15e-9)))
    offset_mid, offset_end = float(big["vcm"][mid] - big["vcm"][0]), float(big["vcm"][-1] - big["vcm"][0])
    mid_s = int(np.argmin(np.abs(big_slew["t"] - 15e-9)))
    offset_mid_s, offset_end_s = float(big_slew["vcm"][mid_s] - big_slew["vcm"][0]), float(big_slew["vcm"][-1] - big_slew["vcm"][0])
    fig, axes = figure(2, 1, size=(6.6, 5.6), constrained_layout=True)
    axes[0].plot(big["t"] * 1e9, big["vod"], color=BLUE, label=f"design of Example 6.7 ({2 * p['ID'] * scale * 1e6:.0f} µA)")
    axes[0].plot(big_slew["t"] * 1e9, big_slew["vod"], "--", color=GREEN, label=f"with (6.73) met ({2 * opt_slew['point']['ID'] * scale * 1e6:.0f} µA)")
    axes[1].plot(big["t"] * 1e9, (big["vcm"] - big["vcm"][0]) * 1e3, color=BLUE)
    axes[1].plot(big_slew["t"] * 1e9, (big_slew["vcm"] - big_slew["vcm"][0]) * 1e3, "--", color=GREEN)
    axes[1].axhline(0, color="gray", linewidth=0.6)
    axes[0].set_ylabel(r"$v_{od}$ (V)")
    axes[1].set_ylabel(r"$v_{cm}$ drift (mV)")
    for ax in axes:
        ax.set_xlabel("Time (ns)")
    axes[0].legend(fontsize=8)
    rep.figure(fig, "fig6_33", f"A {2 * BIG_STEP:.1f} V differential input step: the differential output (top) and the output common mode (bottom) of the final design and of the cheapest "
               "point of the sweep that satisfies (6.73).")
    rep.text(f"""
    (6.73) does not hold for the design: ID2/ID1 = {p['ID2'] / p['ID1']:.2f} against the 1 + CLtot/CC = {1 + p['ratio']:.2f} it asks for. In the large-signal step the two half circuits slew at
    different rates and the output common mode swings by {drift * 1e3:.0f} mV, against {drift_slew * 1e3:.0f} mV in the point that satisfies (6.73), which draws {100 * (opt_slew['point']['ID'] / p['ID'] - 1):.1f} %
    more current before the noise scaling. The common-mode feedback of the bench acts at DC only, so a residue stays: {offset_mid * 1e3:+.1f} mV after the rising step and {offset_end * 1e3:+.1f} mV after the return, against
    {offset_mid_s * 1e3:+.1f} mV and {offset_end_s * 1e3:+.1f} mV for the point that satisfies (6.73). The book calls (6.73) mandatory for a robust design, yet sizes its own design at a point that violates it (its Figure 6.34); a real
    common-mode loop would have to remove this residue within the clock period.
    """)

    # --- values and summary
    for key, value, unit in (("L0", lg2["T0"], ""), ("fu", lg2["fu"], "Hz"), ("pm", lg2["pm"], "deg"), ("ts", settle2["ts"], "s"),
                             ("vn", vn2, "V"), ("vn_unscaled", vn, "V"), ("scale", scale, ""), ("ID_total", 2 * (d2["ID1"] + d2["ID2"]), "A"),
                             ("drift", drift, "V"), ("drift_slewing_point", drift_slew, "V")):
        rep.value(key, value, unit)
    rep.value("devices", {r: {"W": float(d2["devices"][r]["W"]), "L": float(d2["devices"][r]["L"]), "ng": int(d2["devices"][r]["ng"]),
                              "ID": float(d2["devices"][r]["ID"])} for r in ts.ROLES})
    rep.summary("Two-stage OTA sizing and SPICE validation",
                f"{label(cfg)} LV devices scaled by {scale:.3f} to {2 * (d2['ID1'] + d2['ID2']) * 1e6:.0f} µA from the supply; L0 = {lg2['T0']:.0f}, fu = {lg2['fu'] / 1e6:.1f} MHz, "
                f"PM = {lg2['pm']:.1f}°, t_s = {settle2['ts'] * 1e9:.2f} ns, noise = {vn2 * 1e6:.0f} µV",
                devices=sorted(set(cfg.device_name(r) for r in ts.ROLES)))

    rep.heading("Differences from the book")
    rep.bullets([
        f"Noise: ngspice gives {vn * 1e6:.0f} µV for the design that (6.70) puts at 400 µV ({100 * (vn / spec.vod_noise - 1):+.0f} %, the book's {100 * (BOOK['spice']['noise'] / 400e-6 - 1):+.0f} %). Flicker noise and the thermal noise of RZ, which (6.70) leaves out, "
        f"explain most of it (the model: {vn_model * 1e6:.0f} µV) and a high-frequency excess the rest; the book names its approximate noise expression, its γ estimates and the flicker noise. The scaled circuit meets the target.",
        f"Settling: measured from the mid-point of the input step, {settle2['ts'] * 1e9:.2f} ns against {spec.ts * 1e9:.0f} ns; (6.11) is deliberately pessimistic, as the book notes.",
        "Loop gain: the measurement uses Middlebrook's double injection at the gate, and its T0 is taken at 10 kHz, above the pole of the 1 GΩ gate bias resistors.",
        f"(6.73): not met by the design (ID2/ID1 = {p['ID2'] / p['ID1']:.2f} against {1 + p['ratio']:.2f}); the large-signal step shows the common-mode drift and the point that meets it costs {100 * (opt_slew['point']['ID'] / p['ID'] - 1):.1f} % more.",
    ])
    rep.save()


if __name__ == "__main__":
    main()
