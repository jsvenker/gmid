"""Helpers shared by the examples of Chapter 4 (noise, distortion, mismatch).

Everything here works on top of `bookkit`: constants, the book's noise and EKV quantities from the
lookup tables, the harmonic-distortion measurement of a transient simulation, and the netlist
fragments that the examples of this chapter share.
"""

from __future__ import annotations

import concurrent.futures
import os
import re
import sys

import numpy as np
from scipy.interpolate import CubicSpline

# the folder of the examples, for `from bookkit import ...` when a script is started from elsewhere
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookkit import spice, tech  # noqa: E402

KB = tech.kB
Q = tech.q


def ut(mos):
    """Thermal voltage kT/q at the table's temperature."""
    return KB * mos.TEMP / Q


def gamma(mos, **at):
    """The book's gamma, eq. (4.2): STH / (4 k T gm), at a bias point or a ratio (GM_ID=...)."""
    return mos.lookup("STH_GM", **at) / (4 * KB * mos.TEMP)


def snap_length(mos, L):
    """The table's length nearest to L (on a logarithmic scale)."""
    return float(mos.L[np.argmin(np.abs(np.log(mos.L / L)))])


def book_lengths(mos, factors=(1.0, 1.5, 3.0, 6.0)):
    """The book's 60, 100, 200 and 400 nm scaled to this device: its shortest length times
    1, 1.5, 3 and 6, on the nearest lengths of the table."""
    return [snap_length(mos, f * mos.lmin) for f in factors]


def n_slope(mos, L=None, **kw):
    """The subthreshold slope factor from the maximum of gm/ID, as in Example 4.4:
    n = 1 / (UT max(gm/ID)); the lookup uses the default VDS and VSB unless given."""
    gmid = mos.lookup("GM_ID", L=mos.lmin if L is None else L, **kw)
    return 1.0 / (ut(mos) * np.nanmax(gmid))


# --- harmonic distortion of a transient simulation ---------------------------------------------

def harmonic_phasors(t, y, f0, periods, skip=1, per_period=2048, count=5):
    """Fourier coefficients of y(t) over `periods` whole periods of f0 after `skip` periods: element k
    is the coefficient of exp(j 2 pi k f0 t) (element 0 is the mean), so that a component a cos(2 pi k f0 t + phi)
    has |X_k| = a / 2.

    The (non-uniform) samples of the simulator are resampled on a uniform grid of `per_period`
    points per period with a cubic spline; the record holds a whole number of periods, so the
    harmonics fall in single bins and no window is needed.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    period = 1.0 / f0
    t0 = t[0] + skip * period
    n = periods * per_period
    grid = t0 + np.arange(n) * period / per_period
    if grid[-1] > t[-1] + 1e-15:
        raise ValueError("the simulation is shorter than the record asked for")
    # strictly increasing time points (the simulator can repeat one at a breakpoint)
    keep = np.concatenate(([True], np.diff(t) > 0))
    sample = CubicSpline(t[keep], y[keep])(grid)
    spectrum = np.fft.rfft(sample) / n
    return spectrum[: count * periods + 1 : periods]


def harmonics(t, y, f0, periods, skip=1, per_period=2048, count=5):
    """Amplitudes of the DC term and of harmonics 1..count of y(t) (see `harmonic_phasors`):
    `amplitude[0]` is DC, `amplitude[k]` the k-th harmonic's peak."""
    phasors = harmonic_phasors(t, y, f0, periods, skip, per_period, count)
    amplitude = 2 * np.abs(phasors)
    amplitude[0] = phasors[0].real
    return amplitude


def hd_db(amplitude, k):
    """HDk in dB relative to the fundamental of `harmonics`' result."""
    return 20 * np.log10(max(amplitude[k], 1e-300) / amplitude[1])


# the transient options of every distortion run: tight tolerances so that the integration error
# stays far below the distortion being measured
TRAN_OPTIONS = ".options reltol=1e-7 abstol=1e-14 vntol=1e-10 gmin=1e-14 chgtol=1e-18 method=trap"


def tran_lines(f0, periods, steps_per_period=1024, skip=1):
    """Control-block line of the distortion runs: `periods` whole periods after `skip` periods
    of settling, with the time step limited to a 1024th of a period."""
    period = 1.0 / f0
    stop = (periods + skip) * period
    step = period / steps_per_period
    return f"tran {step:.9g} {stop:.9g} 0 {step:.9g}"


def run_parallel(function, items, workers=2):
    """function(item) for each item, up to `workers` at a time (ngspice runs in subprocesses)."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, items))


# --- netlist fragments ---------------------------------------------------------------------------

def igs_lines(mos, W, L, ID, CL, vds=None, name="M1", vgs=None):
    """The intrinsic gain stage of the book's Figure 4.3 for either polarity: transistor `name`,
    an ideal current source ID as its load, CL at the output, and the DC loop that sets the gate
    so that VDS has the wanted value at DC and is open at every frequency (as in Example 3.1).
    Nodes: `out` (drain), `g` (gate, AC input source VIN in series with the DC loop's node gdc).
    `vgs` (the gate-source voltage, e.g. from a lookup) starts the DC solution near the right one."""
    vds = mos.vdd / 2 if vds is None else vds
    if mos.polarity == "n":
        device = mos.instance(name, "out", "g", "0", "0", W=W, L=L)
        load = f"ID vdd out DC {ID}"
        reference = vds
    else:
        device = mos.instance(name, "out", "g", "vdd", "vdd", W=W, L=L)
        load = f"ID out 0 DC {ID}"
        reference = mos.vdd - vds
    lines = [
        device, load, f"VDD vdd 0 {mos.vdd}", f"CL out 0 {CL}", f"VREF ref 0 {reference}",
        "EFB fb 0 out ref 1000", "RFB fb gdc 1G", "CFB gdc 0 1", "VIN g gdc DC 0 AC 1",
    ]
    if vgs is not None:
        gate = vgs if mos.polarity == "n" else mos.vdd - vgs
        lines.append(f".nodeset v(out)={reference} v(g)={gate} v(gdc)={gate} v(fb)={gate}")
    return lines


def fit_white_and_flicker(f, s, fmax, free_exponent=False):
    """S(f) = Sw + Sf / f^alpha fitted to a noise spectrum (relative least squares) for f <= fmax.
    With alpha = 1 (default) the fit is linear in Sw and Sf; `free_exponent` fits alpha as well.
    Returns Sw, Sf, the corner frequency where the flicker part equals the white part,
    (Sf / Sw)^(1/alpha), and alpha."""
    keep = (f <= fmax) & (s > 0)
    f, s = f[keep], s[keep]
    matrix = np.stack([1.0 / s, 1.0 / (f * s)], axis=1)
    (sw, sf), *_ = np.linalg.lstsq(matrix, np.ones_like(s), rcond=None)
    alpha = 1.0
    if free_exponent:
        from scipy.optimize import least_squares

        def residual(x):
            return (np.exp(x[0]) + np.exp(x[1]) * f ** (-x[2])) / s - 1.0

        fit = least_squares(residual, [np.log(sw), np.log(sf), 1.0], x_scale=[1.0, 1.0, 0.1])
        sw, sf, alpha = float(np.exp(fit.x[0])), float(np.exp(fit.x[1])), float(fit.x[2])
    return float(sw), float(sf), float((sf / sw) ** (1.0 / alpha)), float(alpha)


def thermal_noise_lines(f, plot, width=0.01, gain_name="gain1g"):
    """Control-block lines of the per-source noise breakdown at one frequency: the AC gain from VIN
    to v(out) (`gain_name`) and a noise analysis over f to f(1 + width) whose integrated output noise
    of every source of the models is printed (as onoise_total_<instance>_<source>); `plot` is the
    name of the plot that analysis creates for its totals (noise2 when it is the first noise
    analysis of the deck, noise4 when it is the second)."""
    return [
        f"ac lin 1 {f:g} {f:g}", f"let {gain_name} = abs(v(out))", f"print {gain_name}",
        f"noise v(out) vin lin 2 {f:g} {f * (1 + width):g} 1", f"setplot {plot}", "print all",
    ]


def source_noise(sim, probe, f, width=0.01, gain_name="gain1g", kinds=("idid", "igig", "rgate", "flicker")):
    """Input-referred noise density (V^2/Hz) of each source of one PSP instance at f, from the
    breakdown that `thermal_noise_lines` printed: the source's output noise over the band divided
    by the gain at f. `probe` is `Mos.probe(name)`. The PSP model splits the channel's thermal noise
    between two correlated sources, idid and igig: their sum is the table's thermal noise."""
    band = f * width
    return {kind: (sim[f"onoise_total_{probe}_{kind}"] / sim[gain_name]) ** 2 / band for kind in kinds}


# --- thermal noise of the parasitic resistances of the PDK's PSP model ------------------------------------
#
# The tables hold the noise of the channel (STH) and its flicker noise (SFL), not that of the model's resistors:
# the gate resistance of every device and, for the 3.3 V devices, the bulk and well resistances. Their values follow
# from the PDK's own model cards and the instance's geometry (PSP103's Verilog-A code, PSP103_scaling.include), so the
# white noise a netlist shows above STH/gm^2 can be predicted without simulating it.

XGW = 1.0e-7  # distance from the gate contact to the channel edge, PSP103's default (the PDK's subcircuits do not set it), m
NGCON = 2  # gate contacts per finger, as the PDK's subcircuits pass it
_CARD_FIELDS = ("rint", "rvpoly", "rshg", "rgo", "dlsil", "rbulko", "rwello", "lvaro", "lvarl", "lvarw", "wvaro", "wvarl", "wvarw", "efo")
_cards = {}


def psp_card(mos):
    """The parameters of the PSP model card that the PDK's library gives the device (its .model line in
    sg13g2_<family>_parm.lib, the RF twin for an RF device), as the library's expressions: name -> text. Only the
    parameters of `_CARD_FIELDS` that the card sets are returned (the others have PSP103's default, 0, except efo, 1)."""
    name = f"sg13g2_{mos.subckt[5:]}_psp" + ("_rf" if mos.rfmode else "")
    path = os.path.join(os.environ["PDK_ROOT"], os.environ.get("PDK", "ihp-sg13g2"), "libs.tech", "ngspice", "models", f"sg13g2_mos{mos.family}_parm.lib")
    if (path, name) not in _cards:
        with open(path, encoding="utf-8", errors="replace") as file:
            lines = file.read().splitlines()
        start = next(i for i, line in enumerate(lines) if line.lower().startswith(f".model {name} "))
        card = [lines[start]]
        for line in lines[start + 1:]:
            if line.startswith("+"):
                card.append(line[1:])
            elif line.startswith("."):
                break
        pairs = re.findall(r"([A-Za-z_]\w*)\s*=\s*('[^']*'|[^\s]+)", " ".join(card))
        _cards[path, name] = {key.lower(): value for key, value in pairs if key.lower() in _CARD_FIELDS}
    return _cards[path, name]


def psp_value(mos, key, W, L, ng):
    """One parameter of `psp_card` evaluated for an instance of total width W, length L and ng fingers (the library's
    expressions use ng, w, l, rfmode and pre_layout)."""
    card = psp_card(mos)
    if key not in card:
        return 1.0 if key == "efo" else 0.0
    expression = card[key].strip("'")
    return float(eval(expression, {"__builtins__": {}}, dict(ng=ng, w=W, l=L, rfmode=mos.rfmode, pre_layout=1)))


def gate_resistance(mos, W, L, ng):
    """Gate resistance (ohm) between the gate terminal and the intrinsic gate of the PSP device the PDK's subcircuit builds
    for an instance W wide with ng fingers (m = 1): PSP103's RG of one finger, RSHG (Wf / (3 NGCON) + XGW) / (NGCON L)
    + RINT / (Wf Lf) + NF RGO, divided by the NF fingers in parallel (Wf, Lf: the finger's width and length with the
    model's LVAR and WVAR offsets)."""
    p = {key: psp_value(mos, key, W, L, ng) for key in _CARD_FIELDS}
    finger = W / ng
    del_l = p["lvaro"] * (1 + p["lvarl"] * 1e-6 / L) * (1 + p["lvarw"] * 1e-6 / finger)
    del_w = p["wvaro"] * (1 + p["wvarl"] * 1e-6 / L) * (1 + p["wvarw"] * 1e-6 / finger)
    length, width = L + del_l, finger + del_w
    xgwe = max(XGW - 0.5 * del_w, 1e-9)
    per_finger = (p["rshg"] * (width / (3 * NGCON) + xgwe) / (NGCON * (length + p["dlsil"])) + (p["rint"] + p["rvpoly"]) / (width * length) + ng * p["rgo"])
    return max(per_finger, 0.0) / ng


def bulk_resistance(mos, W, L, ng):
    """Bulk and well resistances (ohm, in series between the bulk terminal and the intrinsic bulk) of the same instance:
    PSP103's RBULK and RWELL, NF RBULKO and NF RWELLO per finger, in parallel over the NF fingers."""
    return psp_value(mos, "rbulko", W, L, ng), psp_value(mos, "rwello", W, L, ng)


def parasitic_noise(mos, W, L, ng, gmb_gm):
    """Input-referred white noise (V^2/Hz) of the model's parasitic resistances at low frequency: the gate resistance in
    series with the gate, 4 k T Rg, and the bulk and well resistances in series with the bulk terminal, 4 k T (Rbulk + Rwell) (gmb/gm)^2
    (the drain-current noise of a resistor in the bulk path is gmb^2 4 k T R, which the gate refers through gm)."""
    rbulk, rwell = bulk_resistance(mos, W, L, ng)
    return 4 * KB * mos.TEMP * (gate_resistance(mos, W, L, ng) + (rbulk + rwell) * gmb_gm**2)


def flicker_exponent(mos):
    """The exponent alpha of the model's flicker noise, 1/f^alpha: the card's EFO (1 where it sets none)."""
    return psp_value(mos, "efo", 1.0, 1.0, 1)


# --- the differential pair of the book's Figure 4.20 ---------------------------------------------

def diff_pair_deck(mos, W, L, I0, vid_pk, RL, f0=1e6, periods=8, tag="dp", vds=None, vcm=None, vgs=None, steps=1024,
                   transient=True, vsource=None, vload=None, extra=()):
    """Netlist of the differential amplifier of Figure 4.20 in either polarity: the pair M1, M2
    with the load resistors RL, an ideal tail current I0, bulks on the supply rail of the
    pair's own polarity (grounded for an n-channel pair, as in the book's figure), the gates
    driven by +-vid_pk/2 sine sources at f0 around a common-mode voltage.

    The common-mode voltage is set by a loop (open at AC and over a transient) so that the pair
    sits at VDS = `vds` at DC (default: the table's, half the supply), the point the lookups
    assume; `vcm` fixes it instead. `vgs` (the lookup's gate-source voltage) starts the DC
    solution near the right one, as does `vsource` (the voltage of the sources of the pair). `vload` puts the far ends of
    the load resistors on a source of that voltage instead of the supply rail (ground for a p-channel pair), so that the
    resistance can change at the same bias. Transient (unless `transient` is False): `periods` whole
    periods after one of settling; the differential output (drain of M2 minus drain of M1) is
    written to <tag>.raw. The operating point of M1 is printed as m1_<parameter>, the
    common-mode level as vcm_dc and the source node as vtail.
    """
    vds = mos.vdd / 2 if vds is None else vds
    n_channel = mos.polarity == "n"
    rail = "0" if n_channel else "vdd"
    m1 = mos.instance("M1", "dm", "ip", "s", rail, W=W, L=L)
    m2 = mos.instance("M2", "dp", "im", "s", rail, W=W, L=L)
    far = "vdd" if n_channel else "0"
    if vload is not None:
        far = "vl"
    if n_channel:
        loads = [f"RL1 {far} dm {RL}", f"RL2 {far} dp {RL}"]
        tail = f"I0 s 0 DC {I0}"
        offset = vds
        vd = mos.vdd - I0 / 2 * RL
        vs = vd - vds
        vg = None if vgs is None else vs + vgs
    else:
        loads = [f"RL1 dm {far} {RL}", f"RL2 dp {far} {RL}"]
        tail = f"I0 vdd s DC {I0}"
        offset = -vds
        vd = I0 / 2 * RL
        vs = vd + vds
        vg = None if vgs is None else vs - vgs
    if vsource is not None:
        vs = vsource
    if vcm is None:
        # negative feedback: more common mode lowers VDS of an n-channel pair, and VSD of a p-channel one
        loop = ["EX x 0 s 0 1", f"VOFF y x DC {offset}", "EFB fb 0 dp y 1000", "RFB fb gdc 1G", "CFB gdc 0 1u"]
    else:
        loop = [f"VCM gdc 0 {vcm}"]
        vg = vcm
    nodeset = [] if vg is None else [f".nodeset v(dm)={vd} v(dp)={vd} v(s)={vs} v(gdc)={vg} v(fb)={vg} v(ip)={vg} v(im)={vg}"]
    control = [".control", "op",
               *spice.operating_point("M1", mos, ["id", "gm", "gds", "vgs", "vds", "vsb", "vth", "vdsat", "gmb"]),
               "let vcm_dc = v(gdc)", "print vcm_dc", "let vtail = v(s)", "print vtail"]
    if transient:
        control += [tran_lines(f0, periods, steps), "let vod = v(dp) - v(dm)", f"write {tag}.raw vod"]
    return [
        f"* differential pair of Figure 4.20: {mos.name}, W = {W * 1e6:.3f} um, I0 = {I0 * 1e3:.4f} mA, vid_pk = {vid_pk * 1e3:g} mV",
        *tech.header(mos), TRAN_OPTIONS,
        m1, m2, *loads, tail, f"VDD vdd 0 {mos.vdd}", *([] if vload is None else [f"VL vl 0 {vload}"]), *loop, *nodeset,
        f"VIP ip gdc DC 0 SIN(0 {vid_pk / 2} {f0})", f"VIM im gdc DC 0 SIN(0 {-vid_pk / 2} {f0})",
        *extra, *control, ".endc", ".end",
    ]


def diff_pair_hd(mos, W, L, I0, vid_pk, RL, tag, f0=1e6, periods=8, vcm=None, **kw):
    """Runs the differential amplifier of `diff_pair_deck` and returns its operating point and
    harmonic distortion: a dict with the printed values (`sim`), HD2 and HD3 in dB of the
    differential output, the gain (fundamental over vid_pk), the common-mode voltage and gm/ID.

    Without `vcm`, a first run with the loop that sets VDS finds the common-mode voltage, and the
    transient is run with that voltage fixed: a loop of high gain makes the initial transient
    step of the 3.3 V devices fail to converge at tight tolerances, a fixed bias does not."""
    if vcm is None:
        first = spice.run(f"{tag}_cm", diff_pair_deck(mos, W, L, I0, vid_pk, RL, f0, periods, tag, transient=False, **kw))
        vcm = first["vcm_dc"]
        kw = {key: value for key, value in kw.items() if key not in ("vgs", "vds")}
        kw["vsource"] = first["vtail"]
    sim = spice.run(tag, diff_pair_deck(mos, W, L, I0, vid_pk, RL, f0, periods, tag, vcm=vcm, **kw))
    data = sim.raw(f"{tag}.raw")
    amplitude = harmonics(data["time"].real, data["vod"].real, f0, periods)
    return dict(sim=sim, hd2=hd_db(amplitude, 2), hd3=hd_db(amplitude, 3), gain=amplitude[1] / vid_pk,
                vcm=vcm, g=sim["m1_gm"] / sim["m1_id"], amplitude=amplitude)


def grounded_pair_hd(mos, W, L, I0, vid_pk, vg, vd, tag, f0=1e6, periods=8, steps=1024, extra=()):
    """The differential pair with its drains on ideal voltage sources `vd` (AC grounded, the
    book's Figures 4.18 and 4.19), gates at `vg` +- vid_pk/2, an ideal tail current I0 and the
    bulks on the rail of the pair's polarity. Returns the operating point of M1 (`sim`), HD2 and
    HD3 of the differential drain current (dB) and the differential transconductance. `extra` lines (such as .options) go into the deck."""
    n_channel = mos.polarity == "n"
    rail = "0" if n_channel else "vdd"
    tail = f"I0 s 0 DC {I0}" if n_channel else f"I0 vdd s DC {I0}"
    deck = [
        f"* differential pair with grounded drains: {mos.name}, W = {W * 1e6:.3f} um, I0 = {I0 * 1e3:.4f} mA, vid_pk = {vid_pk * 1e3:g} mV",
        *tech.header(mos), TRAN_OPTIONS, *extra,
        mos.instance("M1", "dm", "ip", "s", rail, W=W, L=L), mos.instance("M2", "dp", "im", "s", rail, W=W, L=L),
        f"VDD vdd 0 {mos.vdd}", tail, f"VDM dm 0 {vd}", f"VDP dp 0 {vd}",
        f"VIP ip 0 DC {vg} SIN({vg} {vid_pk / 2} {f0})", f"VIM im 0 DC {vg} SIN({vg} {-vid_pk / 2} {f0})",
        ".control", "op", *spice.operating_point("M1", mos, ["id", "gm", "vgs", "vds", "vsb"]),
        tran_lines(f0, periods, steps), "let iod = i(vdp) - i(vdm)", f"write {tag}.raw iod",
        ".endc", ".end",
    ]
    sim = spice.run(tag, deck)
    data = sim.raw(f"{tag}.raw")
    amplitude = harmonics(data["time"].real, data["iod"].real, f0, periods)
    return dict(sim=sim, hd2=hd_db(amplitude, 2), hd3=hd_db(amplitude, 3), gm=amplitude[1] / vid_pk,
                g=sim["m1_gm"] / sim["m1_id"], amplitude=amplitude)


# --- distortion from the lookup tables and from the EKV model --------------------------------------

def hd3_pair_ekv(G, q, vid_pk):
    """HD3 (a ratio) of the differential pair, eq. (4.31): G = 1/(n UT) is the largest gm/ID of the
    device, q its normalized inversion charge, vid_pk the differential input amplitude."""
    return G**2 * (1 + 3 * q) / (48 * (1 + 2 * q) ** 3) * vid_pk**2


def q_for_hd3_pair(G, hd3_db, vid_pk):
    """The inversion charge q at which eq. (4.31) gives `hd3_db` for a pair with amplitude vid_pk."""
    from scipy.optimize import brentq

    target = 10 ** (hd3_db / 20)
    return float(np.exp(brentq(lambda lq: hd3_pair_ekv(G, np.exp(lq), vid_pk) - target, np.log(1e-8), np.log(1e6))))


def pair_series(mos, W, RL, **at):
    """Coefficients a1 and a3 of the differential pair of the book's Figure 4.20, transistors W wide, from the tables' derivatives
    of the drain current at a bias point (keywords of `lookup`, arrays are broadcast). RL is the resistance from the supply to
    each drain (RL = 0: the drains sit on ideal voltage sources, the circuit of the book's Figures 4.18 and 4.19); the tail
    current is ideal. With u = vid/2 at one gate and -u at the other, each drain current is a1 u + a3 u^3 (the even terms
    cancel because the tail fixes the sum of the two currents and the common source node takes the second-order movement
    s2 u^2 that does it) and the differential output voltage is RL (a1 vid + a3 vid^3 / 4): a1 = gm / (1 + gds RL), the
    gain per volt of vid being RL a1. The cubic coefficient follows from the series of the drain current in the gate-source
    and drain-source voltages with the load feedback (vds = -RL i - s), by the same coefficient comparison as eqs. (4.39) and
    (4.40); with RL = 0 and gds neglected it is gm3/6 - gm2^2/(2 gm), the book's gm3/24 - gm2^2/(8 gm) per vid^3. The body
    effect of the moving source is left out: in weak inversion its contribution cancels, because the tail current alone
    fixes the pair's characteristic there, and Example 4.4 checks the result against ngspice."""
    d = cs_derivatives(mos, W, **at)
    gm, gds, gm2, x11, gds2, gm3 = d["GM"], d["GDS"], d["GM2"], d["X11"], d["GDS2"], d["GM3"]
    x21, x12, gds3 = d["X21"], d["X12"], d["GDS3"]
    a1 = gm / (1 + gds * RL)
    s2 = (gm2 / 2 - x11 * RL * a1 + gds2 * RL**2 * a1**2 / 2) / (gm + gds)
    a3 = (gm3 / 6 - gm2 * s2 + x11 * s2 * (RL * a1 - 1) + gds2 * RL * a1 * s2 - x21 * RL * a1 / 2
          + x12 * RL**2 * a1**2 / 2 - gds3 * RL**3 * a1**3 / 6) / (1 + gds * RL)
    return a1, a3


def pair_hd3(a1, a3, vid_pk):
    """HD3 (a ratio) of a sine of differential amplitude vid_pk through the pair of `pair_series`: the third harmonic is
    |a3| vid^3 / 16 and the fundamental a1 vid + 3 a3 vid^3 / 16."""
    return np.abs(a3) * vid_pk**2 / 16 / np.abs(a1 + 3 * a3 * vid_pk**2 / 16)


def hd2_cs_table(mos, **at):
    """HD2 per volt of the common-source stage with an AC-grounded drain, eq. (4.26): |gm2/gm1| / 4."""
    return np.abs(mos.lookup("GM2", **at) / mos.lookup("GM", **at)) / 4


# --- the resistively loaded common-source stage of Examples 4.5 and 4.6 -----------------------------

DERIVATIVES = ("GM", "GDS", "GM2", "GDS2", "X11", "GM3", "X21", "X12", "GDS3")


def cs_derivatives(mos, W, **at):
    """The derivatives of the drain current of a transistor W wide at a bias point (keywords of
    `lookup`, arrays are broadcast): gm1, gds1, gm2, gds2, x11, gm3, x21, x12 and gds3, from the tables
    (made for the width mos.W; the derivatives are proportional to the width)."""
    scale = W / mos.W
    return {name: mos.lookup(name, **at) * scale for name in DERIVATIVES}


def cs_taylor(d, Y):
    """Taylor coefficients a1, a2, a3 of the output voltage of a common-source stage with a linear
    load of conductance Y (eqs. 4.39 and 4.40 of the book; the cubic one by the same coefficient
    comparison): v_ds = a1 v_gs + a2 v_gs^2 + a3 v_gs^3. `d` holds the transistor's derivatives
    (`cs_derivatives`); Y may be an array."""
    a1 = -d["GM"] / (Y + d["GDS"])
    a2 = -(d["GM2"] / 2 + d["X11"] * a1 + d["GDS2"] * a1**2 / 2) / (Y + d["GDS"])
    a3 = -(d["GM3"] / 6 + d["X11"] * a2 + d["GDS2"] * a1 * a2 + d["X21"] * a1 / 2 + d["X12"] * a1**2 / 2
           + d["GDS3"] * a1**3 / 6) / (Y + d["GDS"])
    return a1, a2, a3


def cs_hd_from_taylor(a1, a2, a3, vgs_pk):
    """HD2 and HD3 (ratios) of a sine of amplitude vgs_pk through v = a1 x + a2 x^2 + a3 x^3: the
    harmonics are a2 A^2/2 and a3 A^3/4, the fundamental is a1 A + 3 a3 A^3/4."""
    fundamental = np.abs(a1 * vgs_pk + 0.75 * a3 * vgs_pk**3)
    return np.abs(a2) * vgs_pk**2 / 2 / fundamental, np.abs(a3) * vgs_pk**3 / 4 / fundamental


def cs_null(mos, L, g, vds):
    """The load that nulls the second harmonic of a resistively loaded common-source stage at gm/ID = g and
    VDS = vds (arrays are broadcast): the gain from eq. (4.41), the load conductance from (4.42) and the voltage
    across the load from (4.43). Per metre of width: a transistor W wide has the conductance `y_w` x W and the
    current `jd` x W, so that the drop `vr` = ID R does not depend on W. NaN where the gain does not exist or
    the load conductance would be negative."""
    vgs = mos.lookup_vgs(GM_ID=g, L=L, VDS=vds)
    d = cs_derivatives(mos, 1.0, L=L, VGS=vgs, VDS=vds)
    jd = mos.lookup("ID_W", L=L, VGS=vgs, VDS=vds)
    with np.errstate(invalid="ignore", divide="ignore"):
        # the root of (4.41) that is a negative gain, written without a division by gds2 (which can be zero)
        a1 = -d["GM2"] / (d["X11"] + np.sqrt(d["X11"] ** 2 - d["GM2"] * d["GDS2"]))
        y_w = -d["GM"] / a1 - d["GDS"]
        vr = np.where(y_w > 0, jd / y_w, np.nan)
    return dict(vgs=vgs, jd=jd, a1=a1, y_w=y_w, vr=vr, gm_w=d["GM"], gds_w=d["GDS"])


def cs_null_at_supply(mos, L, g, vdd, vds_grid):
    """Table 4.2 and Figure 4.29 of the book (the Matlab code of its p. 214): for each gm/ID in g, the VDS at
    which VDS and the drop across the nulling load add up to the supply `vdd`, found on `vds_grid` by linear
    interpolation (the first root). Returns arrays over g with the keys of `cs_null` and `vds`; NaN where there
    is no root."""
    g = np.atleast_1d(np.asarray(g, dtype=float))
    grid = cs_null(mos, L, g[:, None], np.asarray(vds_grid)[None, :])
    f = vdd - np.asarray(vds_grid)[None, :] - grid["vr"]
    out = {key: np.full(len(g), np.nan) for key in (*grid, "vds")}
    for k in range(len(g)):
        ok = np.isfinite(f[k, :-1]) & np.isfinite(f[k, 1:]) & (np.sign(f[k, :-1]) != np.sign(f[k, 1:]))
        index = np.nonzero(ok)[0]
        if len(index) == 0:
            continue
        i = index[0]
        t = f[k, i] / (f[k, i] - f[k, i + 1])
        for key in grid:
            out[key][k] = grid[key][k, i] + t * (grid[key][k, i + 1] - grid[key][k, i])
        out["vds"][k] = vds_grid[i] + t * (vds_grid[i + 1] - vds_grid[i])
    return out


def cs_resistor_deck(mos, W, L, R, vdd, vds, vin_pk, tag, vg=None, vgs_hint=None, f0=1e6, periods=8, CL=1e-12,
                     transient=True, ac_file=None):
    """Netlist of a common-source stage with the resistor R as its load, either polarity (a p-channel
    device has its source on the supply and its load to ground), driven by a sine of amplitude
    vin_pk at f0 in series with the gate bias. Without `vg`, a loop that is open at AC and over a
    transient sets the gate bias so that VDS has the wanted value at DC (the circuit of the book's
    Figure 3.5); with `vg` the bias is a fixed source (the transient of the loop's circuit does not
    converge at tight tolerances). `vgs_hint` starts the DC solution near the right one. Prints
    the operating point of M1 (m1_...), v(g) as vg_dc, the AC gain from the input source at 1 kHz as av0,
    and with `transient` writes v(out) of `periods` whole periods to <tag>.raw; with `ac_file` an AC sweep
    from 1 MHz to 1 THz of v(out) goes to that raw file."""
    n_channel = mos.polarity == "n"
    if n_channel:
        device, load = mos.instance("M1", "out", "g", "0", "0", W=W, L=L), f"R1 vdd out {R}"
        out_dc, gate_hint = vds, vgs_hint
    else:
        device, load = mos.instance("M1", "out", "g", "vdd", "vdd", W=W, L=L), f"R1 out 0 {R}"
        out_dc, gate_hint = vdd - vds, None if vgs_hint is None else vdd - vgs_hint
    if vg is None:
        bias = [f"VREF ref 0 {out_dc}", "EFB fb 0 out ref 1000", "RFB fb gdc 1G", "CFB gdc 0 1"]
    else:
        bias = [f"VG gdc 0 {vg}"]
        gate_hint = vg
    nodeset = [f".nodeset v(out)={out_dc}"] + ([] if gate_hint is None else [f".nodeset v(g)={gate_hint} v(gdc)={gate_hint}"])
    control = [".control", "op", *spice.operating_point("M1", mos, ["id", "gm", "gds", "vgs", "vds", "vsb"]),
               "let vg_dc = v(g)", "print vg_dc", "ac lin 1 1e3 1e3", "let av0 = abs(v(out))", "print av0"]
    if transient:
        control += [tran_lines(f0, periods, 1024), f"write {tag}.raw v(out)"]
    if ac_file:
        control += ["ac dec 20 1e6 1e12", f"write {ac_file} v(out)"]
    return [
        f"* common-source stage with a resistor: {mos.name}, W = {W * 1e6:.3f} um, R = {R:.2f} ohm, VDS = {vds:.4f} V",
        *tech.header(mos), TRAN_OPTIONS, device, load, f"VDD vdd 0 {vdd}", f"CL out 0 {CL}", *bias, *nodeset,
        f"VIN g gdc DC 0 SIN(0 {vin_pk} {f0}) AC 1", *control, ".endc", ".end",
    ]


def cs_resistor_hd(mos, W, L, R, vdd, vds, vin_pk, tag, f0=1e6, periods=8, **kw):
    """Runs `cs_resistor_deck`: a first run finds the gate bias that puts VDS at the wanted value,
    the transient is run with that bias fixed. Returns the second run's printed values (`sim`),
    HD2 and HD3 of the output voltage (dB), the fundamental over vin_pk (`gain`, the large-signal
    gain, a1 of the book up to its sign), the gate bias (`vg`) and the DC output voltage."""
    ac_file = kw.pop("ac_file", None)
    first = spice.run(f"{tag}_dc", cs_resistor_deck(mos, W, L, R, vdd, vds, vin_pk, tag, transient=False, **kw))
    kw = {key: value for key, value in kw.items() if key != "vgs_hint"}
    sim = spice.run(tag, cs_resistor_deck(mos, W, L, R, vdd, vds, vin_pk, tag, vg=first["vg_dc"], f0=f0, periods=periods,
                                          ac_file=ac_file, **kw))
    data = sim.raw(f"{tag}.raw")
    phasors = harmonic_phasors(data["time"].real, data["v(out)"].real, f0, periods)
    amplitude = 2 * np.abs(phasors)
    amplitude[0] = phasors[0].real
    # for a sine input the ratio of the second harmonic to the square of the fundamental is a2/a1^2 of the
    # Taylor series, with its sign: it crosses zero at the null, where HD2 only shows a notch
    return dict(sim=sim, hd2=hd_db(amplitude, 2), hd3=hd_db(amplitude, 3), gain=amplitude[1] / vin_pk, vg=first["vg_dc"],
                vout=amplitude[0], amplitude=amplitude, a2_over_a1sq=float((phasors[2] / phasors[1] ** 2).real))


# --- Monte Carlo mismatch of the current mirror of Example 4.7 --------------------------------------

def mirror_bias(mos, L, g):
    """Current density (A/m) and VGS (V) of a diode-connected transistor (VDS = VGS) at gm/ID = g, a number or an array
    (numbers or arrays back), found by iterating the tables."""
    g = np.asarray(g, dtype=float)
    vds = np.full(g.shape, mos.vdd / 2)
    for _ in range(8):
        vgs = mos.lookup_vgs(GM_ID=g, L=L, VDS=vds)
        vds = vgs
    jd = mos.lookup("ID_W", GM_ID=g, L=L, VDS=vds)
    return (float(jd), float(vgs)) if g.ndim == 0 else (jd, vgs)


def mirror_decks(mos, W, L, ID, runs, seed, tag, off=()):
    """The two netlists of the current mirror of the book's Figure 4.31 in either polarity: M1 diode-connected on the current
    ID, M2 with its drain held at the voltage of M1's gate (equal VDS, so that only mismatch makes the currents differ).
    The first deck has no mismatch and prints the operating point of M1; the second repeats `runs` draws of the PDK's mismatch
    models (`mm_ok=1`, library section mos_<corner>_mismatch, random seed `seed`) and prints the standard deviation
    `sd` and the mean `mu` of ID2/ID - 1 and writes the samples (vector `err`) to <tag>.raw. `off` names the parts of the
    PDK's mismatch that are switched off: "vt" (delvto), "beta" (factuo), "geometry" (dw and dl)."""
    n_channel = mos.polarity == "n"
    rail = "0" if n_channel else "vdd"
    prefix = f"sg13g2_{mos.family}_{mos.polarity}mos"
    overrides = {"vt": ("delvto",), "beta": ("factuo",), "geometry": ("dw", "dl")}
    params = [f".param {prefix}_{name}_mm=0" for part in off for name in overrides[part]]
    supply = [] if n_channel else [f"VDD vdd 0 {mos.vdd}"]
    source = f"I1 0 g DC {ID}" if n_channel else f"I1 g 0 DC {ID}"
    body = lambda mm: [
        mos.instance("M1", "g", "g", rail, rail, W=W, L=L) + (" mm_ok=1" if mm else ""),
        mos.instance("M2", "d2", "g", rail, rail, W=W, L=L) + (" mm_ok=1" if mm else ""),
        "E2 dd 0 g 0 1", "VS2 dd d2 0", source, *supply,
    ]
    nominal = [
        f"* current mirror, nominal: {mos.name}, W = {W * 1e6:.3f} um, L = {L * 1e6:.3f} um, ID = {ID * 1e6:.3f} uA", *tech.header(mos),
        *body(False), ".control", "op", *spice.operating_point("M1", mos, ["id", "gm", "vgs", "vds", "vth"]), "print abs(i(vs2))", ".endc", ".end",
    ]
    monte_carlo = [
        f"* current mirror, Monte Carlo: {mos.name}, W = {W * 1e6:.3f} um, L = {L * 1e6:.3f} um, ID = {ID * 1e6:.3f} uA, {runs} runs, off = {off}",
        f".lib {mos.library} mos_{mos.corner}_mismatch", f".options TEMP = {mos.temperature} TNOM = {mos.temperature}", *params,
        *body(True), ".control", f"set rndseed={seed}", f"let n = {runs}", "let i = 0", "let err = vector(n)",
        "while i < n", "  reset", "  op", f"  let err[i] = abs(i(vs2)) / {ID} - 1", "  let i = i + 1", "end",
        "let sd = stddev(err)", "let mu = mean(err)", "print sd mu", f"write {tag}.raw err", ".endc", ".end",
    ]
    return nominal, monte_carlo


def mirror_mc(mos, W, L, ID, runs, seed, tag, off=()):
    """Runs `mirror_decks`: the operating point of M1 (`op`, with its printed values) and the Monte Carlo of the relative
    current error of the mirror. Returns the dict `op` (printed values of the nominal run), `sd` (sample standard deviation)
    and `mu` of the error, the samples `err`, and `dropped`, the values of the draws that were left out: a current error
    of 100 % or more is not a mismatch effect at these sizes but a failed solution of the operating point, which ngspice
    now and then returns as an absurd number (1.4e18 in one of the 2000 draws of one run)."""
    nominal, monte_carlo = mirror_decks(mos, W, L, ID, runs, seed, tag, off)
    op = spice.run(f"{tag}_op", nominal)
    sim = spice.run(tag, monte_carlo)
    err = np.asarray(sim.raw(f"{tag}.raw")["err"].real, dtype=float)
    valid = np.isfinite(err) & (np.abs(err) < 1.0)
    return dict(op=op, sd=float(np.std(err[valid], ddof=1)), mu=float(np.mean(err[valid])), err=err[valid], runs=runs, dropped=err[~valid])


def mirror_sensitivity(mos, W, L, vgs, tag):
    """Deterministic sensitivities of one mirror transistor to the PDK's mismatch parameters at the gate voltage `vgs` and
    VDS = VGS, found by altering the instance parameters of the PSP device by +-1 % (`factuo`, the mobility factor) and
    +-1 mV (`delvto`): `beta` = d ln ID / d ln(factuo) (1 in the book's eq. 4.45, which takes the current factor to follow the
    mobility one to one), `vt` = -d ln ID / d delvto (1/V, gm/ID in eq. 4.49) and `id` (A) of the unaltered device."""
    n_channel = mos.polarity == "n"
    rail = "0" if n_channel else "vdd"
    v = vgs if n_channel else mos.vdd - vgs
    probe = "@" + mos.probe("M1")
    lines = [f"* mismatch sensitivities of {mos.name}, W = {W * 1e6:.3f} um, L = {L * 1e6:.3f} um, VGS = {vgs:.4f} V", *tech.header(mos), f"VG g 0 {v}", f"VD d 0 {v}"]
    if not n_channel:
        lines.append(f"VDD vdd 0 {mos.vdd}")
    lines += [mos.instance("M1", "d", "g", rail, rail, W=W, L=L), ".control"]
    for label, parameter, value in (("i0", "factuo", 1), ("fp", "factuo", 1.01), ("fm", "factuo", 0.99), ("vp", "delvto", 0.001), ("vm", "delvto", -0.001)):
        lines += [f"alter {probe}[factuo] = {value if parameter == 'factuo' else 1}", f"alter {probe}[delvto] = {value if parameter == 'delvto' else 0}",
                  "op", f"let {label} = abs(i(VD))", f"print {label}"]
    lines += [".endc", ".end"]
    sim = spice.run(tag, lines)
    return dict(id=sim["i0"], beta=(sim["fp"] - sim["fm"]) / sim["i0"] / 0.02, vt=-(sim["vp"] - sim["vm"]) / sim["i0"] / 0.002)
