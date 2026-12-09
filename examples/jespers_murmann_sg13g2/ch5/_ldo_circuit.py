"""The low-dropout regulator of the book's Figure 5.13, as Examples 5.2 and 5.3 use it.

    M1        p-channel series (pass) transistor, source at VDD, drain at VOUT, gate at V1
    Mpa, Mpb  p-channel mirror load of the differential amplifier (Mpa diode-connected, Mpb's drain at V1)
    Mna, Mnb  n-channel differential pair: Mna's gate is VOUT (the feedback), Mnb's gate VREF; tail current 2 IDn
    RL, CL    the load: YL = 1/RL = ID/VOUT and the load capacitance

Sizing (the book's pages 255 to 260): (gm/ID)1 and L1 of M1 give A1 = gm1/(YL + gds1); the amplifier has the
mirror gate length Lp, the pair length Ln, the source voltage VS of the pair (its gate sits at VOUT, its drain
at VD = VDD - VGS1, its bulk at ground) and gives Aa = (gm/ID)n / ((gds/ID)n + (gds/ID)p); the loop gain is
A1 Aa. Frequency behaviour (pages 261 to 263): the small-signal model of the book's Figure 5.13(b), whose
transfer functions (5.13) to (5.15) are written out below (`transfer_vdd`, `transfer_vref`, `loop_gain`,
`open_loop_poles`, `zero`) and solved for the load capacitance by `cl_for_cancellation`.
"""

from __future__ import annotations

import numpy as np

from bookkit import spice, tech

VDD = 1.2
VOUT = 0.9
IL = 10e-3
DROPOUT = VDD - VOUT
TAIL_FRACTION = 0.02  # of IL: 2 IDn = 0.2 mA
LP = LN = 0.5e-6
RL = VOUT / IL
YL = 1 / RL
GM_ID1 = 10.0  # the book's pick of the series transistor's inversion level
L1 = 0.13e-6   # the shortest channel of the LV devices, for the book's 100 nm


# ---- sizing with the lookup tables ---------------------------------------------------------------

def series(pmos, gm_id, l1, vdd=VDD, vout=VOUT, il=IL):
    """M1 at an inversion level and length: gain A1 = gm1/(YL + gds1), width, gate voltage, capacitances."""
    gm_id = np.asarray(gm_id, dtype=float)
    at = dict(GM_ID=gm_id, VDS=vdd - vout, L=l1)
    gds_id = pmos.lookup("GDS_ID", **at)
    jd = pmos.lookup("ID_W", **at)
    w = il / jd
    return dict(
        gm_id=gm_id, L=l1, W=w, VGS=pmos.lookup_vgs(**at), gds_id=gds_id, gm=gm_id * il, gds=gds_id * il,
        A1=gm_id / (1 / vout + gds_id), gm_gds=gm_id / gds_id, vdsat=pmos.lookup("VDSAT", **at),
        Cgs=w * pmos.lookup("CGS_W", **at), Cgd=w * pmos.lookup("CGD_W", **at), Cdd=w * pmos.lookup("CDD_W", **at),
        psr_ol=1 + (il / vout) / (gds_id * il),
    )


def common_source_curves(pmos, gm_id, vout, l1, vdd=VDD, il=IL):
    """Width and small-signal resistance 1/gds of a p-channel series transistor at inversion level `gm_id`
    for regulated voltages `vout` (an array): the book's Figures 5.11 and 5.12."""
    at = dict(GM_ID=gm_id, VDS=vdd - np.asarray(vout, dtype=float), L=l1)
    return il / pmos.lookup("ID_W", **at), 1 / (il * pmos.lookup("GDS_ID", **at))


def follower(nmos, v1, l1, vdd=VDD, vout=VOUT, il=IL):
    """The n-channel common-drain series device of Figure 5.10(a): gate at V1, source at VOUT, drain at VDD
    (bulk at ground, VSB = VOUT): width for IL, and the stage's gain gm/(gm + gmb + gds + YL)."""
    vout = np.asarray(vout, dtype=float)
    at = dict(VGS=v1 - vout, VDS=vdd - vout, VSB=vout, L=l1)
    jd = nmos.lookup("ID_W", **at)
    w = il / jd
    gm, gmb, gds = (w * nmos.lookup(name + "_W", **at) for name in ("GM", "GMB", "GDS"))
    return dict(W=w, VGS=v1 - vout, gm_id=gm / il, gain=gm / (gm + gmb + gds + il / vout))


def amplifier(nmos, pmos, vgs1, vs, vout=VOUT, vdd=VDD, ln=LN, lp=LP):
    """The pair's gm/ID and gds/ID, the mirror's gds/ID and the gain Aa = gm/(gds_n + gds_p) on a grid: rows
    for each VGS1 of the pass device (they set the drain voltage VD = VDD - VGS1 of the pair and the mirror's
    gate-source and drain-source voltage), columns for each source voltage VS of the pair."""
    vgs1 = np.atleast_1d(np.asarray(vgs1, dtype=float))[:, None]
    vs = np.atleast_1d(np.asarray(vs, dtype=float))[None, :]
    vd = vdd - vgs1
    gds_idp = pmos.lookup("GDS_ID", VGS=vgs1, VDS=vgs1, L=lp)
    at = dict(VGS=vout - vs, VDS=vd - vs, VSB=vs, L=ln)
    gm_idn, gds_idn = nmos.lookup("GM_ID", **at), nmos.lookup("GDS_ID", **at)
    return dict(gm_idn=gm_idn, gds_idn=gds_idn, gds_idp=np.broadcast_to(gds_idp, gm_idn.shape), Aa=gm_idn / (gds_idn + gds_idp), VS=np.broadcast_to(vs, gm_idn.shape))


def optimum_gm_id_n(nmos, pmos, ser, ln=LN, lp=LP, vout=VOUT, vdd=VDD, step=0.5):
    """The inversion level of the pair at the maximum of the loop gain A1 Aa behind the pass device `ser`
    (scalars), rounded to `step` S/A: the book reads it off its Figure 5.14."""
    vs = np.arange(0.01, 0.6, 0.002)
    amp = amplifier(nmos, pmos, float(ser["VGS"]), vs, vout, vdd, ln, lp)
    loop = float(ser["A1"]) * amp["Aa"][0]
    k = int(np.nanargmax(loop))
    return round(float(amp["gm_idn"][0, k]) / step) * step


def design(nmos, pmos, ser, gm_id_n, vout=VOUT, vdd=VDD, il=IL, ln=LN, lp=LP):
    """The amplifier at a transconductance efficiency gm_id_n of the pair, behind the pass device `ser` (a dict
    of `series`, scalars): VS by lookup (the source sits where the pair has gm_id_n), the widths of the pair
    and the mirror for the tail current, and gma, gdsa, Aa, the loop gain, PSR and the output resistance."""
    idn = TAIL_FRACTION * il / 2
    vgs1 = float(ser["VGS"])
    vd = vdd - vgs1
    vgs_n = float(nmos.lookup_vgs(GM_ID=gm_id_n, VDB=vd, VGB=vout, L=ln))
    vs = vout - vgs_n
    at = dict(VGS=vgs_n, VDS=vd - vs, VSB=vs, L=ln)
    gds_idn = float(nmos.lookup("GDS_ID", **at))
    jdn = float(nmos.lookup("ID_W", **at))
    gds_idp = float(pmos.lookup("GDS_ID", VGS=vgs1, VDS=vgs1, L=lp))
    jdp = float(pmos.lookup("ID_W", VGS=vgs1, VDS=vgs1, L=lp))
    aa = gm_id_n / (gds_idn + gds_idp)
    gma, gdsa = gm_id_n * idn, (gds_idn + gds_idp) * idn
    a1 = float(ser["A1"])
    return dict(
        IDn=idn, gm_id_n=gm_id_n, VS=vs, VD=vd, VDSn=vd - vs, VGSn=vgs_n, gds_idn=gds_idn, gds_idp=gds_idp, Aa=aa,
        Wn=idn / jdn, Wp=idn / jdp, Ln=ln, Lp=lp, gma=gma, gdsa=gdsa, loop=a1 * aa,
        PSR=float(ser["psr_ol"]) + float(ser["gm_gds"]) * aa,
        Rout=1 / (float(ser["gm"]) * aa), Rout_exact=1 / (float(ser["gm"]) * aa + YL + float(ser["gds"])),
    )


def sized(nmos, pmos, l1=L1, gm_id1=GM_ID1, ln=LN, lp=LP):
    """The design of Example 5.2 for the given devices: the pass device at gm_id1 and l1 (dicts of floats) and
    the amplifier at the inversion level of the pair that maximizes the loop gain."""
    ser = {k: float(v) for k, v in series(pmos, gm_id1, l1).items()}
    amp = design(nmos, pmos, ser, optimum_gm_id_n(nmos, pmos, ser, ln, lp), ln=ln, lp=lp)
    return ser, amp


# ---- the small-signal model of Figure 5.13(b): equations (5.13) to (5.15) ----------------------------------

def coefficients(ser, amp, cl):
    """The elements of the small-signal model: gm1, gds1, Cgs1, Cgd1 of the pass device, gma and gdsa of the
    amplifier, the load YL and CL."""
    return dict(gm1=float(ser["gm"]), gds1=float(ser["gds"]), cgs=float(ser["Cgs"]), cgd=float(ser["Cgd"]),
                yl=YL, gma=float(amp["gma"]), gdsa=float(amp["gdsa"]), cl=float(cl))


def with_(c, **changes):
    """A copy of the coefficients with some elements changed (c = with_(c, cl=1e-9))."""
    return {**c, **changes}


def numerator_vdd(c):
    """N2, N1, N0 of (5.14): the transfer function from the supply to the output is (N2 s^2 + N1 s + N0) / (D2 s^2 + D1 s + D0)."""
    return (c["cgs"] * c["cgd"],
            c["cgs"] * c["gds1"] + c["cgd"] * (c["gm1"] + c["gds1"] + c["gdsa"]),
            c["gds1"] * c["gdsa"])


def denominator(c):
    """D2, D1, D0 of (5.14), the characteristic polynomial of the closed loop."""
    return (c["cl"] * (c["cgs"] + c["cgd"]) + c["cgs"] * c["cgd"],
            c["cl"] * c["gdsa"] + (c["yl"] + c["gds1"]) * (c["cgs"] + c["cgd"]) + c["cgd"] * (c["gm1"] + c["gdsa"] - c["gma"]),
            (c["yl"] + c["gds1"]) * c["gdsa"] + c["gm1"] * c["gma"])


def denominator_open(c):
    """The same polynomial of the loop with its feedback input cut (the poles of the amplifier, (5.13))."""
    d2, d1, d0 = denominator(c)
    return d2, d1 + c["cgd"] * c["gma"], d0 - c["gm1"] * c["gma"]


def _polyval(coefficients_, s):
    return np.polyval(coefficients_, s)


def transfer_vdd(c, f):
    """vout/vdd of (5.14) at frequencies f (Hz)."""
    s = 2j * np.pi * np.asarray(f, dtype=float)
    return _polyval(numerator_vdd(c), s) / _polyval(denominator(c), s)


def transfer_vref(c, f):
    """vout/vref of the closed loop: gma (gm1 - s Cgd1) / D(s), from the same model."""
    s = 2j * np.pi * np.asarray(f, dtype=float)
    return c["gma"] * (c["gm1"] - s * c["cgd"]) / _polyval(denominator(c), s)


def loop_gain(c, f):
    """The loop gain T(s) = gma (gm1 - s Cgd1) / D_open(s): A1 Aa at low frequency (positive: the loop is a negative-feedback one)."""
    s = 2j * np.pi * np.asarray(f, dtype=float)
    return c["gma"] * (c["gm1"] - s * c["cgd"]) / _polyval(denominator_open(c), s)


def open_loop_poles(c):
    """The poles of (5.13) as approximations, in rad/s: p1 and p2 (negative), and the right half-plane zero z."""
    r1, r2 = 1 / c["gdsa"], 1 / (c["yl"] + c["gds1"])
    a1 = c["gm1"] * r2
    t_miller = r1 * (c["cgs"] + c["cgd"] * (1 + a1)) + r2 * (c["cgd"] + c["cl"])
    p1 = -1 / t_miller
    p2 = -t_miller / (r1 * r2 * (c["cgs"] * c["cgd"] + c["cl"] * (c["cgs"] + c["cgd"])))
    return p1, p2, c["gm1"] / c["cgd"]


def zero(c):
    """The significant zero of (5.14) in rad/s: the root of the numerator nearest to the origin (negative),
    and the book's approximation (5.15) of it."""
    roots = np.roots(numerator_vdd(c))
    exact = roots[np.argmin(np.abs(roots))].real
    approx = -c["gdsa"] / (c["cgs"] + c["cgd"] * (1 + c["gm1"] / c["gds1"]))
    return exact, approx


def closed_loop_poles(c):
    """The two poles of (5.14) in rad/s (a pair of numbers, complex when they form a conjugate pair)."""
    return np.roots(denominator(c))


def cl_complex_range(c):
    """The load capacitances between which the poles of (5.14) are a complex pair: the roots of the discriminant
    D1^2 - 4 D2 D0, a quadratic in CL (None when it has no real positive roots)."""
    c0 = with_(c, cl=0.0)
    d2_0, d1_0, d0 = denominator(c0)
    a2 = c["cgs"] + c["cgd"]
    # D2 = a2 CL + d2_0 ; D1 = gdsa CL + d1_0
    quad = [c["gdsa"] ** 2, 2 * c["gdsa"] * d1_0 - 4 * d0 * a2, d1_0 ** 2 - 4 * d0 * d2_0]
    roots = np.roots(quad)
    roots = np.sort(roots[np.isreal(roots)].real)
    roots = roots[roots > 0]
    return (float(roots[0]), float(roots[-1])) if len(roots) == 2 else None


def cl_for_cancellation(c):
    """The load capacitance at which a pole of (5.14) lies on the zero of the numerator (exact root), and
    that zero: D(z) = 0 is linear in CL."""
    z, _ = zero(c)
    c0 = with_(c, cl=0.0)
    d2_0, d1_0, d0 = denominator(c0)
    a2 = c["cgs"] + c["cgd"]
    # D(z) = (a2 CL + d2_0) z^2 + (gdsa CL + d1_0) z + d0 = 0
    cl = -(d2_0 * z * z + d1_0 * z + d0) / (a2 * z * z + c["gdsa"] * z)
    return float(cl), float(z)


def remaining_pole(c):
    """With a pole on the zero, the other pole of (5.14) (rad/s, negative): the product of the poles is D0/D2."""
    d2, _, d0 = denominator(c)
    z, _ = zero(c)
    return float(d0 / d2 / z)


def small_signal(op, vdd=0.0, vref=0.0):
    """The low-frequency small-signal solution of the five transistors (an ideal tail current source, the
    load YL) with the conductances an `op` run printed: the AC voltages at out, v1, xa and s for the AC
    voltages vdd and vref. Unlike the book's one-node model of the amplifier (gma and gdsa), it keeps the
    mirror's diode node; it is what ngspice's AC analysis solves at low frequency."""
    g = lambda key: op[key]
    a, b = np.zeros((4, 4)), np.zeros(4)
    i_out, i_v1, i_xa, i_s = 0, 1, 2, 3
    a[i_out, i_out] += g("m1_gds") + YL
    a[i_out, i_v1] += g("m1_gm")
    b[i_out] += (g("m1_gm") + g("m1_gds")) * vdd
    a[i_v1, i_xa] += g("mpb_gm")
    a[i_v1, i_v1] += g("mpb_gds") + g("mnb_gds")
    a[i_v1, i_s] += -(g("mnb_gm") + g("mnb_gds"))
    b[i_v1] += (g("mpb_gm") + g("mpb_gds")) * vdd - g("mnb_gm") * vref
    a[i_xa, i_xa] += g("mpa_gm") + g("mpa_gds") + g("mna_gds")
    a[i_xa, i_out] += g("mna_gm")
    a[i_xa, i_s] += -(g("mna_gm") + g("mna_gds"))
    b[i_xa] += (g("mpa_gm") + g("mpa_gds")) * vdd
    a[i_s, i_out] += g("mna_gm")
    a[i_s, i_xa] += g("mna_gds")
    a[i_s, i_v1] += g("mnb_gds")
    a[i_s, i_s] += -(g("mna_gm") + g("mna_gds") + g("mnb_gm") + g("mnb_gds"))
    b[i_s] += -g("mnb_gm") * vref
    out, v1, xa, s = np.linalg.solve(a, b)
    return dict(out=out, v1=v1, xa=xa, s=s)


# ---- ngspice -------------------------------------------------------------------------------------------

def mos_lines(nmos, pmos, ser, amp, l1, closed=True):
    """The netlist of the regulator without sources: nodes vdd, out, v1 (gate of M1), xa (diode of Mpa), s (tail),
    and `gn` (gate of Mna: `out` when the loop is closed)."""
    return [
        pmos.instance("M1", "out", "v1", "vdd", "vdd", W=float(ser["W"]), L=l1),
        pmos.instance("Mpa", "xa", "xa", "vdd", "vdd", W=amp["Wp"], L=amp["Lp"]),
        pmos.instance("Mpb", "v1", "xa", "vdd", "vdd", W=amp["Wp"], L=amp["Lp"]),
        nmos.instance("Mna", "xa", "out" if closed else "gn", "s", "0", W=amp["Wn"], L=amp["Ln"]),
        nmos.instance("Mnb", "v1", "ref", "s", "0", W=amp["Wn"], L=amp["Ln"]),
    ]


def operating_lines(nmos, pmos):
    lines = []
    for name, mos in (("M1", pmos), ("Mpa", pmos), ("Mpb", pmos), ("Mna", nmos), ("Mnb", nmos)):
        lines += spice.operating_point(name, mos, ["id", "vgs", "vds", "vsb", "gm", "gds", "vdsat", "cgs", "cgd", "cdd"])
    return lines


def deck(nmos, pmos, ser, amp, l1, kind, cl=0.0, gdsa_scale=1.0, points=40, fmin=1.0, fmax=1e10, name="ldo", analysis=None, vdd=VDD, ix="DC 0"):
    """A deck of the regulator for one analysis; `kind` is
        "op"    DC operating point of the closed loop (VREF = VOUT), printed with the transistors' parameters
        "loop"  the loop opened at the gate of Mna (a DC feedback through 1 MOhm and 1 F that is open at every AC frequency)
                and a 1 V AC source there: v(out)/1 V is minus the loop gain, v(v1) the gain Aa
        "psr"   the closed loop with 1 V AC on VDD: v(out) is 1/PSR (the line-regulation transfer of the book's (5.14))
        "rout"  the closed loop with 1 A AC into VOUT: v(out) is the output resistance
        "ref"   the closed loop with 1 V AC on VREF: v(out) is the closed-loop gain (5.10)
        "custom" the closed loop with the control lines `analysis`, which may use the extra source IX (a current
                drawn from VOUT, `ix`: 0 A DC by default) and the supply VDD
    The AC analyses write {name}_{kind}.raw with v(out), v(v1). `gdsa_scale` changes the output conductance
    of the amplifier (at node v1) by that factor in AC only: an extra conductance (scale - 1) gdsa to the supply
    behind a 1 F capacitor (the book's model has the amplifier's output conductance between the gate of M1 and VDD)."""
    closed = kind != "loop"
    lines = [
        f"* {name}: low-dropout regulator, analysis {kind}",
        *tech.header(nmos, pmos),
        f"VDD vdd 0 DC {vdd}" + (" AC 1" if kind == "psr" else ""),
        f"VREF ref 0 DC {VOUT}" + (" AC 1" if kind == "ref" else ""),
        f"RL out 0 {RL}",
        *mos_lines(nmos, pmos, ser, amp, l1, closed=closed),
        f"ITAIL s 0 DC {2 * amp['IDn']}",
    ]
    if cl:
        lines.append(f"CL out 0 {cl}")
    lines.append(f"IX out 0 {ix}" + (" AC 1" if kind == "rout" else ""))
    if kind == "loop":
        lines += ["RFB out gdc 1MEG", "CFB gdc 0 1", "VIN gn gdc DC 0 AC 1"]
    if gdsa_scale != 1.0:
        lines += [f"GX v1 qx v1 qx {(gdsa_scale - 1) * amp['gdsa']:.6g}", "CX qx vdd 1"]
    lines.append(f".nodeset v(out)={VOUT} v(v1)={amp['VD']:.6g} v(xa)={amp['VD']:.6g} v(s)={amp['VS']:.6g}")
    control = [".control"]
    if kind == "op":
        control += ["op", *operating_lines(nmos, pmos), "print v(out) v(v1) v(xa) v(s)"]
    elif kind == "custom":
        control += list(analysis)
    else:
        control += ["op", "print v(out) v(v1) v(xa) v(s)", f"ac dec {points} {fmin:g} {fmax:g}", f"write {name}_{kind}.raw v(out) v(v1)"]
    return [*lines, *control, ".endc", ".end"]
