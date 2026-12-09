"""Shared by Examples 3.2 to 3.7 (the intrinsic gain stage trade-off studies of Section 3.1.4 to 3.1.7):
the lookups of the studies, the crossing searches, the sizing of the stage and its ngspice deck.

The stage is the book's Figure 3.5: one transistor, an ideal current source as its load, a capacitor CL, the
gate bias found by a DC feedback loop that is open at every frequency of the analysis.
"""

from __future__ import annotations

import numpy as np

from bookkit import spice, tech

FAN_OUT_MIN = 10  # fT/fu below it the quasi-static model of the stage does not hold at fu (Section 3.1.1)
COLORS = {"sg13_lv_nmos": "tab:blue", "sg13_lv_pmos": "tab:red", "sg13_hv_nmos": "tab:green", "sg13_hv_pmos": "tab:orange"}
SHORT = {"sg13_lv_nmos": "LV n", "sg13_lv_pmos": "LV p", "sg13_hv_nmos": "HV n", "sg13_hv_pmos": "HV p"}


def devices():
    """The four standard devices at tt, 27 C."""
    return {name: tech.device(name) for name in tech.STANDARD}


def fine_lengths(mos, lmax=10e-6, points=170):
    """The device's gate lengths of the studies: its table's own lengths up to lmax, with geometric
    steps in between (the lookups interpolate L on a logarithmic scale)."""
    own = mos.L[mos.L <= lmax * (1 + 1e-9)]
    return np.unique(np.concatenate([own, np.geomspace(own[0], own[-1], points)]))


def gain_ft(mos, gm_id, L, vds=None):
    """|Av0| = gm/gds and fT = gm/(2 pi Cgg) at a grid of gm/ID (rows) and L (columns); NaN where the
    device does not reach the gm/ID (the book's lookup(nch,'GM_GDS','GM_ID',gmID,'L',L))."""
    kw = {} if vds is None else dict(VDS=vds)
    g, l = np.asarray(gm_id, dtype=float)[:, None], np.asarray(L, dtype=float)[None, :]
    gain = mos.lookup("GM_GDS", GM_ID=g, L=l, **kw)
    ft = mos.lookup("GM_CGG", GM_ID=g, L=l, **kw) / (2 * np.pi)
    return gain, ft


def crossing(x, Y, level, which="first"):
    """For each column of Y (rows run along x) the x where the column crosses `level`, interpolated
    linearly; NaN if it does not. `which` picks "first" or "last" of several crossings."""
    x = np.asarray(x, dtype=float)
    Y = np.asarray(Y, dtype=float)
    out = np.full(Y.shape[1], np.nan)
    for j in range(Y.shape[1]):
        y = Y[:, j] - level
        ok = np.isfinite(y)
        idx = np.nonzero(ok[:-1] & ok[1:] & (np.sign(y[:-1]) * np.sign(y[1:]) <= 0) & (y[:-1] != y[1:]))[0]
        if len(idx) == 0:
            continue
        i = idx[0] if which == "first" else idx[-1]
        t = y[i] / (y[i] - y[i + 1])
        out[j] = x[i] + t * (x[i + 1] - x[i])
    return out


def ft_locus(mos, ft_target, gm_id_axis, L, vds=None):
    """The gm/ID at which fT = ft_target for each L (the bold black line of Figure 3.10(a)) and the gain
    there (NaN where fT = ft_target is out of reach). fT falls with gm/ID from its maximum in strong inversion;
    of the two gm/ID with the same fT on both sides of that maximum the larger one is taken."""
    gain, ft = gain_ft(mos, gm_id_axis, L, vds)
    g = crossing(gm_id_axis, ft, ft_target, which="last")
    ok = np.isfinite(g)
    a = np.full(len(L), np.nan)
    if ok.any():
        kw = {} if vds is None else dict(VDS=vds)
        a[ok] = mos.lookup("GM_GDS", GM_ID=g[ok], L=np.asarray(L)[ok], **kw)
    return g, a


def size_igs(mos, gm_id, L, gm, vds=None):
    """The book's flow of Figure 3.4: gm fixed by fu and the load, the current from gm/ID, the width from
    the current density. Scalars or equal-length arrays; returns every quantity the studies tabulate."""
    vds = mos.vdd / 2 if vds is None else vds
    at = dict(GM_ID=gm_id, L=L, VDS=vds, VSB=0.0)
    ID = gm / np.asarray(gm_id, dtype=float)
    jd = mos.lookup("ID_W", **at)
    W = ID / jd
    gain = mos.lookup("GM_GDS", **at)
    ft = mos.lookup("GM_CGG", **at) / (2 * np.pi)
    return dict(gm=gm, gm_id=gm_id, ID=ID, jd=jd, W=W, L=L, VDS=vds, VGS=mos.lookup_vgs(**at), gain=gain, ft=ft,
                VA=ID * gain / gm, cdd_w=mos.lookup("CDD_W", **at), cgg=W * mos.lookup("CGG_W", **at))


def simulate_igs(name, mos, W, L, ID, CL, vds=None, vgs=None, f_start=1e3, f_stop=2e11, options=(), points_per_decade=100):
    """The stage in ngspice (the book's Figure 3.5), n- or p-channel. `options` are extra `.options`
    settings (tolerances for nanoamp currents), `vgs` the lookup's gate voltage, which starts the DC solution
    next to its end point (a p-channel stage otherwise settles in a state with the gate at hundreds of volts). Prints the operating point of M1 and measures
    |Av0| at ten times f_start and the unity-gain frequency; the AC response goes to <name>_ac.raw."""
    vds = mos.vdd / 2 if vds is None else vds
    p = mos.polarity == "p"
    source = "vdd" if p else "0"
    ref = mos.vdd - vds if p else vds
    guess = [] if vgs is None else [f".nodeset v(g)={mos.vdd - vgs if p else vgs:.9g} v(gdc)={mos.vdd - vgs if p else vgs:.9g} v(fb)={mos.vdd - vgs if p else vgs:.9g} v(out)={ref:.9g}"]
    deck = [
        f"* {name}: intrinsic gain stage",
        *tech.header(mos),
        *options,
        *guess,
        mos.instance("M1", "out", "g", source, source, W=W, L=L),
        f"ID out 0 DC {ID:.9g}" if p else f"ID vdd out DC {ID:.9g}",
        f"VDD vdd 0 {mos.vdd}",
        f"CL out 0 {CL}",
        f"VREF ref 0 {ref:.9g}",
        "EFB fb 0 out ref 1000",
        "RFB fb gdc 1G",
        "CFB gdc 0 1",
        "VIN g gdc DC 0 AC 1",
        ".control",
        "op",
        *spice.operating_point("M1", mos),
        f"ac dec {points_per_decade} {f_start:g} {f_stop:g}",
        f"meas ac av0 find vm(out) at={10 * f_start:g}",
        "meas ac fu when vm(out)=1",
        f"write {name}_ac.raw v(out)",
        ".endc",
        ".end",
    ]
    return spice.run(name, deck)


def size_with_cdd(mos, gm_id, L, gm_target, cl, vds=None, iterations=5):
    """The book's iterative sizing of Section 3.1.7 (Example 3.7): the current and the width that realize
    gm = 2 pi GBW (CL + Cdd) with Cdd of the width found in the step before. Returns the history of ID, W and
    Cdd (the first entry is the design without Cdd)."""
    vds = mos.vdd / 2 if vds is None else vds
    jd = mos.lookup("ID_W", GM_ID=gm_id, L=L, VDS=vds)
    cdd_w = mos.lookup("CDD_W", GM_ID=gm_id, L=L, VDS=vds)
    cdd, history = 0.0, []
    for _ in range(iterations):
        gm = gm_target * (cl + cdd) / cl
        ID = gm / gm_id
        W = ID / jd
        cdd = W * cdd_w
        history.append(dict(gm=gm, ID=ID, W=W, cdd=cdd))
    return history
