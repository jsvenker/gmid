"""The constant-gm bias circuit of the book's Figure 5.1, as Examples 5.1 and 5.10 use it.

    M3, M4   p-channel mirror, W3 = W4, source at VDD (M3 diode-connected)
    M1, M2   n-channel mirror, W1 > W2, M2 diode-connected, M1's source at the resistor R
    node p   drain of M1 and M3 (gates of M3, M4);  node g  drain of M2 and M4 (gates of M1, M2)
    node s   source of M1, top of R;                the bulk of M1 is tied to its source (VSB1 = 0)

The sizing follows the book's page 240: the p-channel mirror is balanced (VDS3 = VDS4) so that the
sum of the diode voltages VGS2 + VSG3 is the supply, and the width ratio W1/W2 and R = VR/ID fix the
point where ID1 = ID2. `sweep` is the book's loop over (gm/ID)2, `solve` the "Matlab" procedure
of Example 5.10 that shifts VGS2 until ID1 = ID3 for any corner, temperature and supply.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

VDD = 1.2
VR = 0.1
ID = 50e-6
L = 0.5e-6
R = VR / ID


def vgs_diode(mos, gm_id, l=L):
    """VGS of a diode-connected transistor (VDS = VGS) at an inversion level: the lookup at the
    default VDS first, then repeated at the VGS found until it no longer changes."""
    vgs = mos.lookup_vgs(GM_ID=gm_id, L=l)
    for _ in range(6):
        vgs = mos.lookup_vgs(GM_ID=gm_id, L=l, VDS=vgs)
    return vgs


def sweep(nch, pch, gm_id2, vdd=VDD, vr=VR, i_d=ID, l=L, vsb1=0.0):
    """The book's loop over the inversion level of M2: for each (gm/ID)2 the gate-source voltage
    of M2, the current densities of M2, M1 and M3 and from them the widths for ID = 50 uA.
    `vsb1` is the source-bulk voltage of M1 (0: its bulk is tied to its source)."""
    gm_id2 = np.asarray(gm_id2, dtype=float)
    vgs2 = vgs_diode(nch, gm_id2, l)
    vgs1 = vgs2 - vr
    vsg3 = vdd - vgs2
    jd2 = nch.lookup("ID_W", VGS=vgs2, VDS=vgs2, L=l)
    jd1 = nch.lookup("ID_W", VGS=vgs1, VDS=vgs1, VSB=vsb1, L=l)
    jd3 = pch.lookup("ID_W", VGS=vsg3, VDS=vsg3, L=l)
    return dict(
        gm_id2=gm_id2, VGS2=vgs2, VGS1=vgs1, VSG3=vsg3, W1=i_d / jd1, W2=i_d / jd2, W3=i_d / jd3,
        gm_id1=nch.lookup("GM_ID", VGS=vgs1, VDS=vgs1, VSB=vsb1, L=l),
        gm_id3=pch.lookup("GM_ID", VGS=vsg3, VDS=vsg3, L=l),
        gm_id2_check=nch.lookup("GM_ID", VGS=vgs2, VDS=vgs2, L=l),
    )


def at_width(nch, pch, w2, **kwargs):
    """The point of the sweep where M2 is w2 wide (the book takes W2 = 15 um)."""
    gm_id2 = brentq(lambda g: float(sweep(nch, pch, g, **kwargs)["W2"]) - w2, 5.0, 25.0, xtol=1e-9)
    point = sweep(nch, pch, gm_id2, **kwargs)
    return {key: float(value) for key, value in point.items()}


def currents(nch, pch, d, vgs2, vdd=VDD, r=R, l=L):
    """The chain of lookups of Example 5.10 for one gate voltage of M2 (a number or an array): the
    current ID2 of M2, the gate voltage of M4 that carries it at VSD4 = VDD - VGS2, the current ID3 of
    the diode-connected M3 at that voltage (= ID1 by Kirchhoff's law at node p), the drop across R, and
    with it ID1 of M1, whose gate and drain voltages are then known. The widths are those of `d`."""
    vgs2 = np.asarray(vgs2, dtype=float)
    id2 = d["W2"] * nch.lookup("ID_W", VGS=vgs2, VDS=vgs2, L=l)
    vsg4 = pch.lookup_vgs(ID_W=id2 / d["W3"], VDS=vdd - vgs2, L=l)
    id3 = d["W3"] * pch.lookup("ID_W", VGS=vsg4, VDS=vsg4, L=l)
    drop = r * id3
    id1 = d["W1"] * nch.lookup("ID_W", VGS=vgs2 - drop, VDS=vdd - vsg4 - drop, L=l)
    return dict(VGS2=vgs2, ID1=id1, ID2=id2, ID3=id3, ID4=id2, VSG4=vsg4, VR=drop, Vp=vdd - vsg4)


def solve(nch, pch, d, vdd=VDD, r=R, l=L, window=0.12):
    """Example 5.10's procedure on the lookup tables of any corner and temperature: shift VGS2 until
    ID1 = ID3 (the zero of ID1 - ID3 nearest to the design's VGS2 within `window`), and return the
    currents, the node voltages and gm2 there."""

    def error(vgs2):
        c = currents(nch, pch, d, vgs2, vdd, r, l)
        return float(c["ID1"] - c["ID3"])

    grid = np.linspace(d["VGS2"] - window, d["VGS2"] + window, 49)
    errors = np.array([error(v) for v in grid])
    crossings = np.nonzero(np.isfinite(errors[:-1] * errors[1:]) & (errors[:-1] * errors[1:] <= 0))[0]
    if len(crossings) == 0:
        raise ValueError("ID1 - ID3 has no zero within the search window")
    k = crossings[np.argmin(np.abs(grid[crossings] - d["VGS2"]))]
    vgs2 = brentq(error, grid[k], grid[k + 1], xtol=1e-12)
    point = {key: float(value) for key, value in currents(nch, pch, d, vgs2, vdd, r, l).items()}
    point["gm2"] = float(d["W2"] * nch.lookup("GM_W", VGS=vgs2, VDS=vgs2, L=l))
    return point


def core(nch, pch, d, l=L, r=R, vsb_bulk="s"):
    """The netlist of the four transistors and R (nodes: vdd, p, g, s). M1's bulk is the node
    `vsb_bulk`: "s" (tied to its source) or "0" (the common substrate)."""
    return [
        pch.instance("M3", "p", "p", "vdd", "vdd", W=d["W3"], L=l),
        pch.instance("M4", "g", "p", "vdd", "vdd", W=d["W3"], L=l),
        nch.instance("M1", "p", "g", "s", vsb_bulk, W=d["W1"], L=l),
        nch.instance("M2", "g", "g", "0", "0", W=d["W2"], L=l),
        f"R1 s 0 {r}",
    ]


def probes(nch, pch):
    """The PSP devices' parameters that a sweep saves: the drain currents and gm of all four."""
    names = {"m1": nch, "m2": nch, "m3": pch, "m4": pch}
    return " ".join(f"@{mos.probe(name)}[{what}]" for name, mos in names.items() for what in ("ids", "gm"))
