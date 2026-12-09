"""Shared by examples 3.8 to 3.13: common-source and differential stages with the lookup tables.

Helpers that these six examples use more than once: lookups that tolerate unreachable
operating points (NaN), the sizing of a common-source stage with active load (Examples 3.8 and
3.9), the EKV extraction XTRACT2 of the book's Appendix 1 and the large-signal characteristic of the
differential pair of Section 3.3, and the DC loop that sets a stage's output voltage in ngspice.
"""

from __future__ import annotations

import numpy as np

from bookkit import spice, tech

kB = 1.380649e-23
q_e = 1.602176634e-19


def is_p(mos):
    return mos.polarity == "p"


def lookup_nan(mos, out, **kwargs):
    """`mos.lookup` where an unreachable value (NaN) in a cross-lookup's ratio stays NaN
    instead of raising: the keywords' arrays broadcast, only the finite points are looked up."""
    keys = {k.upper(): v for k, v in kwargs.items()}
    ratios = [k for k in keys if k not in ("L", "VDS", "VSB", "VGS", "METHOD")]
    arrays = np.broadcast_arrays(*[np.asarray(v, dtype=float) for k, v in keys.items() if k != "METHOD"])
    names = [k for k in keys if k != "METHOD"]
    shape = arrays[0].shape
    flat = {k: np.ravel(a) for k, a in zip(names, arrays)}
    ok = np.ones(flat[names[0]].shape, dtype=bool)
    for k in ratios:
        ok &= np.isfinite(flat[k])
    result = np.full(ok.shape, np.nan)
    if ok.any():
        sub = {k: v[ok] for k, v in flat.items()}
        if "METHOD" in keys:
            sub["METHOD"] = keys["METHOD"]
        result[ok] = np.ravel(mos.lookup(out, **sub))
    return result.reshape(shape) if shape else float(result[0])


# --- Example 3.8 and 3.9: the CS stage with active load -------------------------------------------

def size_igs(drv, VDD, fu, CL, FO, L=None):
    """Example 3.3, option (i) with self-loading ignored (as the book): the length and gm/ID that
    maximize the gain of an intrinsic gain stage at the transit frequency fT = FO fu, VDS = VDD/2."""
    if L is None:
        L = np.arange(drv.lmin, 1.0e-6 + 1e-12, 5e-9)
    vds = VDD / 2
    gm_id = lookup_nan(drv, "GM_ID", GM_CGG=2 * np.pi * fu * FO, L=L, VDS=vds)
    gain = lookup_nan(drv, "GM_GDS", GM_ID=gm_id, L=L, VDS=vds)
    if not np.isfinite(gain).any():
        return dict(feasible=False)
    b = int(np.nanargmax(gain))
    gm = 2 * np.pi * fu * CL
    ID = gm / gm_id[b]
    W = ID / float(drv.lookup("ID_W", GM_ID=gm_id[b], L=L[b], VDS=vds))
    return dict(feasible=True, L1=float(L[b]), gm_id1=float(gm_id[b]), gain=float(gain[b]), ID=ID, W1=W,
                VGS1=float(drv.lookup_vgs(GM_ID=gm_id[b], L=L[b], VDS=vds)), sweep=dict(L1=L, gm_id1=gm_id, gain=gain))


def size_active_load(drv, load, VDD, fu, CL, FO, gm_id2, L2, L1=None, iterations=10):
    """The book's flow of Example 3.8 for one load length: sweep L1, get (gm/ID)1 from the transit
    frequency fT = FO fu and the gain from (3.12), take the maximum, de-normalize with self-loading.

    `drv` and `load` are devices of opposite polarity (the driver's source on its rail, the load
    mirrored), VOUT = VDD/2, so both have |VDS| = VDD/2. Returns a dict; the sweep over L1 is in
    `sweep`."""
    vds = VDD / 2
    if L1 is None:
        L1 = np.arange(drv.lmin, 0.8e-6 + 1e-12, 5e-9)
    gm_id1 = lookup_nan(drv, "GM_ID", GM_CGG=2 * np.pi * fu * FO, L=L1, VDS=vds)
    gds_id1 = lookup_nan(drv, "GDS_ID", GM_ID=gm_id1, L=L1, VDS=vds)
    gds_id2 = float(load.lookup("GDS_ID", GM_ID=gm_id2, L=L2, VDS=vds))
    gain = gm_id1 / (gds_id1 + gds_id2)
    if not np.isfinite(gain).any():
        return dict(feasible=False, sweep=dict(L1=L1, gm_id1=gm_id1, gain=gain))
    b = int(np.nanargmax(gain))
    L1b, gm_id1b = float(L1[b]), float(gm_id1[b])
    jd1 = float(drv.lookup("ID_W", GM_ID=gm_id1b, L=L1b, VDS=vds))
    cdd_w1 = float(drv.lookup("CDD_W", GM_ID=gm_id1b, L=L1b, VDS=vds))
    jd2 = float(load.lookup("ID_W", GM_ID=gm_id2, L=L2, VDS=vds))
    cdd_w2 = float(load.lookup("CDD_W", GM_ID=gm_id2, L=L2, VDS=vds))
    cself = 0.0
    history = []
    for _ in range(iterations):
        gm = 2 * np.pi * fu * (CL + cself)
        ID = gm / gm_id1b
        W1, W2 = ID / jd1, ID / jd2
        cdd1, cdd2 = W1 * cdd_w1, W2 * cdd_w2
        cself = cdd1 + cdd2
        history.append(ID)
    return dict(
        feasible=True, drv=drv.name, load=load.name, VDD=VDD, CL=CL, fu=fu, L1=L1b, L2=L2, gm_id1=gm_id1b, gm_id2=gm_id2,
        gain=float(gain[b]), gm=gm, ID=ID, W1=W1, W2=W2, cdd1=cdd1, cdd2=cdd2, cself=cself, history=history,
        VGS1=float(drv.lookup_vgs(GM_ID=gm_id1b, L=L1b, VDS=vds)),
        VGS2=float(load.lookup_vgs(GM_ID=gm_id2, L=L2, VDS=vds)),
        vout=VDD / 2, vds=vds,
        fT=float(drv.lookup("GM_CGG", GM_ID=gm_id1b, L=L1b, VDS=vds)) / (2 * np.pi),
        vdsat1=float(drv.lookup("VDSAT", GM_ID=gm_id1b, L=L1b, VDS=vds)),
        vdsat2=float(load.lookup("VDSAT", GM_ID=gm_id2, L=L2, VDS=vds)),
        sweep=dict(L1=L1, gm_id1=gm_id1, gain=gain, gds_id1=gds_id1, gds_id2=gds_id2),
    )


def stage_deck(drv, load, d, name, extra=(), analyses=()):
    """ngspice deck of the actively loaded CS stage (Figure 3.23(a)) for a design `d` of
    `size_active_load`: the load's gate at its lookup bias, the driver's gate set by a DC loop that
    is open at AC (as in Example 3.1) so that VOUT is the wanted one. Works for either polarity."""
    VDD = d["VDD"]
    p = is_p(drv)
    rail1 = "vdd" if p else "0"  # the driver's source
    rail2 = "0" if p else "vdd"  # the load's source
    vg2 = d["VGS2"] if p else VDD - d["VGS2"]
    vg1 = VDD - d["VGS1"] if p else d["VGS1"]  # the lookup's guess of the driver's gate, a start for the solver
    return [
        f"* {name}", *tech.header(drv, load),
        drv.instance("M1", "out", "g", rail1, rail1, W=d["W1"], L=d["L1"]),
        load.instance("M2", "out", "g2", rail2, rail2, W=d["W2"], L=d["L2"]),
        f"VDD vdd 0 {VDD}",
        f"VG2 g2 0 {vg2}",
        f"CL out 0 {d['CL']}",
        f"VREF ref 0 {d['vout']}",
        "EFB fb 0 out ref 1000",
        "RFB fb gdc 1G",
        "CFB gdc 0 1",
        "VIN g gdc DC 0 AC 1",
        f".nodeset v(out)={d['vout']} v(g)={vg1} v(gdc)={vg1} v(fb)={vg1}",
        *extra,
        ".control",
        "op",
        *spice.operating_point("M1", drv),
        *spice.operating_point("M2", load),
        "print v(g)",
        *analyses,
        ".endc",
        ".end",
    ]


# --- EKV model of Appendix 1 and Section 3.3 -------------------------------------------------------

def xtract2(vgs, jd, rho=0.6, temperature=300.0):
    """The book's XTRACT2 (Appendix 1): subthreshold slope factor n, threshold voltage VT and
    specific current density JS from a drain current density curve JD(VGS) (A/m), reference point at
    gm/ID = rho * max(gm/ID)."""
    ut = kB * temperature / q_e
    vgs = np.asarray(vgs, dtype=float)
    jd = np.asarray(jd, dtype=float)
    keep = jd > 0
    vgs, jd = vgs[keep], jd[keep]
    gm_id = np.gradient(np.log(jd), vgs)  # d ln(JD)/d VGS = gm/ID
    peak = int(np.nanargmax(gm_id))
    M = gm_id[peak]
    n = 1 / (M * ut)
    target = rho * M
    # the reference point on the strong-inversion side of the maximum
    side = np.arange(peak, len(vgs))
    k = side[np.argmax(gm_id[side] <= target)]
    # interpolate between k-1 and k
    x0, x1 = gm_id[k - 1], gm_id[k]
    t = (x0 - target) / (x0 - x1) if x0 != x1 else 0.0
    vgs0 = vgs[k - 1] + t * (vgs[k] - vgs[k - 1])
    jd0 = float(np.exp(np.log(jd[k - 1]) + t * (np.log(jd[k]) - np.log(jd[k - 1]))))
    q0 = 1 / rho - 1
    vp0 = ut * (2 * (q0 - 1) + np.log(q0))
    vt = vgs0 - n * vp0
    i0 = q0 ** 2 + q0
    return dict(n=float(n), VT=float(vt), JS=jd0 / i0, UT=ut, M=float(M))


def ekv_diffpair(n, ut, i0, vid, points=4001):
    """Large-signal characteristic of the differential pair by the book's equations (3.16) to (3.19):
    returns iod/I0 = (iD1 - iD2)/I0 and the incremental source voltage vs at the differential input
    `vid`. `i0` is the tail current normalized to the specific current (I0/IS)."""
    m = np.linspace(0.0005, 1.9995, points)
    i2 = 0.5 * i0 * m
    q2 = 0.5 * (np.sqrt(1 + 4 * i2) - 1)
    q1 = 0.5 * (-1 + np.sqrt(1 + 4 * (i0 - q2 ** 2 - q2)))
    vg = n * ut * (2 * (q2 - q1) + np.log(q2 / q1))
    order = np.argsort(vg)
    vg_s, i2_s = vg[order], i2[order]
    iod = 2 * np.interp(vid, vg_s, i2_s) / i0 - 1  # iD1 - iD2 over I0, with iD2 from the table above
    q0 = 0.5 * (np.sqrt(1 + 4 * i0 / 2) - 1)
    vs = ut * (2 * q0 - (q1 + q2) + np.log(q0 / np.sqrt(q1 * q2)))
    return iod, np.interp(vid, vg_s, vs[order])
