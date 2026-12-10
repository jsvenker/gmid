"""The basic OTA of Section 6.1 (Figure 6.2), shared by examples 6.1 to 6.3.

What is here: the book's design equations (6.5) to (6.37) on the lookup tables, the sweeps of
Examples 6.1 and 6.3, a model of the circuit that keeps what the book neglects (the drain
junction, the gate-bulk capacitance, the output conductance, and for transistor tail and loads
their conductance, capacitance and noise: `refined_from_elements`, `loop_shape`), the table-driven
transient of the circuit (`TableOta`: nonlinear drain currents and capacitances from the tables), the
design flows built on them (`design_for_bandwidth`, `design_for_settling`), the netlist of Figure 6.8
with ideal or transistor sources, and the analysis of its simulations.

Conventions of all three examples
- The input pair is biased as the book's Figure 6.8 does: the output common mode lies VDS = VDD/2
  above the source (the lookups' default), the source sits VTAIL above its rail (the
  tail current source), a p-channel pair mirrors that with its well at its source. The circuit with
  transistors names its own tail node and output common mode (`vs`, `vocm` of the design).
- Every capacitance, current and conductance is per half circuit (one device); the pair's
  differential quantities follow the book: noise counts both devices, SR = 2 ID / CLtot.
"""

from __future__ import annotations

import functools

import numpy as np

from bookkit import spice, tech

kB = tech.kB

VDD = 1.2          # V, supply of the LV devices (the book's Figure 6.8)
VDS = VDD / 2      # V, the lookups' default and the book's choice for every lookup of the chapter
VTAIL = 0.2        # V, what the ideal tail current source is given above (below) its rail
R_BIAS = 50e6      # ohm, the gate bias resistors of Figure 6.8 (they set DC only)
CM_GAIN = 1.0      # A/V, gain of the ideal common-mode feedback: a current into both outputs per volt of common-mode error

# the book's specification (Examples 6.1 to 6.3)
G = 2.0
FO = 1.0
ED = 1e-3          # dynamic settling error
VN = 100e-6        # V rms, total integrated differential output noise
TS = 1.1e-9        # s (Example 6.3)
FU = 1e9           # Hz (Examples 6.1 and 6.2)

GM_ID_GRID = np.arange(3.0, 29.1, 0.01)


def is_n(mos):
    return mos.polarity == "n"


def condition(mos, d=None):
    """Bias of every lookup of the input pair: VDS = VDD/2; the n-channel pair's bulk is the grounded
    substrate, so its source sits VTAIL above the bulk; the p-channel pair's well is at its source. A design `d`
    with its own tail node `vs` and output common mode `vocm` (the circuit with transistors) has them instead."""
    if d is not None and is_n(mos) and "vs" in d:
        return {"VDS": d["vocm"] - d["vs"], "VSB": d["vs"]}
    return {"VDS": VDS, "VSB": VTAIL if is_n(mos) else 0.0}


def gamma_n(mos, L, gm_id):
    """Thermal-noise factor of the table, STH / (4 k T gm), at the pair's bias."""
    return mos.lookup("STH_GM", GM_ID=gm_id, L=L, **condition(mos)) / (4 * kB * mos.TEMP)


def f_ti(mos, L, gm_id):
    """The book's omega_Ti / 2 pi = gm / (2 pi Cgs) at the pair's bias (Hz)."""
    return mos.lookup("GM_CGS", GM_ID=gm_id, L=L, **condition(mos)) / (2 * np.pi)


# ---- Example 6.1: feedback factor and K factor ---------------------------------------------------

def beta_of(wu_over_wti, g=G, fo=FO):
    """(6.24): the feedback factor for a given omega_u / omega_Ti. The formula also has a branch with
    omega_u/omega_Ti > 1 + G where beta exceeds beta_max, which is not a circuit: NaN there."""
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = (1 - (1 + fo * g) * wu_over_wti) / (1 + g - wu_over_wti)
    return np.where((beta > 0) & (beta <= (1 + 1e-9) / (1 + g)), beta, np.nan)


def k_sweep(mos, L, fu, g=G, fo=FO, gm_id=GM_ID_GRID, wti=None):
    """beta (6.24) and the K factor (6.25) = 1 / (beta^2 gm/ID) along gm/ID (wti: omega_Ti along gm/ID
    if the caller has it, which saves the lookup in a loop over fu)."""
    if wti is None:
        wti = mos.lookup("GM_CGS", GM_ID=gm_id, L=L, **condition(mos))
    beta = beta_of(2 * np.pi * fu / wti, g, fo)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = 1 / beta ** 2 / gm_id
    return {"gm_id": gm_id, "wti": wti, "beta": beta, "beta_rel": beta * (1 + g), "K": k}


def minimum(sweep, g=G):
    """The point of minimum K of a sweep (None where the device cannot meet fu at all)."""
    if not np.any(np.isfinite(sweep["K"])):
        return None
    i = int(np.nanargmin(sweep["K"]))
    beta_rel = float(sweep["beta_rel"][i])
    return {"i": i, "gm_id": float(sweep["gm_id"][i]), "fTi": float(sweep["wti"][i] / (2 * np.pi)),
            "beta": float(sweep["beta"][i]), "beta_rel": beta_rel, "K": float(sweep["K"][i]),
            "cgs_ratio": 1 / beta_rel - 1}


def noise_current_factor(mos, L, gm_id, fu, k, vn=VN):
    """ID = 2 k T gamma omega_u K / vn^2 (6.17): the current of a point of the K curve."""
    return 2 * kB * mos.TEMP * gamma_n(mos, L, gm_id) * 2 * np.pi * fu * k / vn ** 2


# ---- Example 6.2: the design ----------------------------------------------------------------------

def design(mos, L, fu, gm_id, beta, g=G, fo=FO, vn=VN, ed=ED, gamma=None):
    """The sizing steps of Example 6.2 for a given gm/ID and feedback factor beta: CLtot from the
    noise (6.15), gm from the bandwidth (6.8), ID, W, the capacitors (6.9), Cgd and CF.
    gamma: the book's constant noise factor (left out: the table's at this gm/ID)."""
    at = condition(mos)
    wu = 2 * np.pi * fu
    gamma = float(gamma_n(mos, L, gm_id)) if gamma is None else float(gamma)
    kt = kB * mos.TEMP
    cltot = 2 * gamma * kt / (beta * vn ** 2)
    gm = cltot * wu / beta
    ID = gm / gm_id
    jd = float(mos.lookup("ID_W", GM_ID=gm_id, L=L, **at))
    W = ID / jd
    cftot = cltot / (fo * g + 1 - beta)
    cs = g * cftot
    cl = fo * cs

    def cap(name):
        return float(W * mos.lookup(name, GM_ID=gm_id, L=L, **at))

    cgd, cgs, cgg, cdd = cap("CGD_W"), cap("CGS_W"), cap("CGG_W"), cap("CDD_W")
    gm_gds = float(mos.lookup("GM_GDS", GM_ID=gm_id, L=L, **at))
    l0 = beta * gm_gds
    return {
        "VDSAT": float(mos.lookup("VDSAT", GM_ID=gm_id, L=L, **at)), "VT": float(mos.lookup("VT", GM_ID=gm_id, L=L, **at)),
        "L": L, "fu": fu, "gm_id": float(gm_id), "beta": float(beta), "beta_rel": float(beta) * (1 + g), "beta_max": 1 / (1 + g), "gamma": gamma,
        "CLtot": cltot, "gm": gm, "ID": ID, "JD": jd, "W": W, "ng": mos.fingers(W),
        "CFtot": cftot, "CS": cs, "CL": cl, "Cgd": cgd, "CF": cftot - cgd, "Cgs": cgs, "Cgg": cgg,
        "Cdb": cdd - cgd, "Cdd": cdd,
        "VGS": float(mos.lookup_vgs(GM_ID=gm_id, L=L, **at)),
        "gm_gds": gm_gds, "L0": l0, "eps_s": -1 / l0, "eps_s_exact": -1 / (1 + l0),
        "tau": 1 / wu, "ts": np.log(1 / ed) / wu,
        "fTi": float(f_ti(mos, L, gm_id)), "g": g, "fo": fo, "vn": vn, "ed": ed,
    }


def design_at_optimum(mos, L, fu, g=G, fo=FO, vn=VN, ed=ED, gm_id=GM_ID_GRID):
    """The minimum-current design of Examples 6.1 and 6.2 (None if the device cannot meet fu)."""
    sweep = k_sweep(mos, L, fu, g, fo, gm_id)
    best = minimum(sweep, g)
    if best is None or not 10 <= best["i"] <= len(gm_id) - 11:
        return None     # no design, or a minimum at the edge of the swept inversion levels (beyond gm/ID = 3 S/A)
    d = design(mos, L, fu, best["gm_id"], best["beta"], g, fo, vn, ed)
    d["K"] = best["K"]
    return d


def design_fixed_beta(mos, L, fu, rel, g=G, fo=FO, vn=VN, ed=ED, gamma=None):
    """The book's short design flow (page 331): beta = rel * beta_max, then Cgs follows from beta and the
    capacitor ratios, gm from the bandwidth, and the inversion level from the required omega_Ti = gm/Cgs by
    a lookup (which does not involve the noise: gamma only scales the sizes). None if the device cannot
    reach that omega_Ti."""
    beta = rel / (1 + g)
    wti = 2 * np.pi * fu * (fo * g + 1 - beta) / (beta * (1 / beta - 1 - g))
    gm_id = float(mos.lookup("GM_ID", GM_CGS=wti, L=L, **condition(mos)))
    if not np.isfinite(gm_id):
        return None
    return design(mos, L, fu, gm_id, beta, g, fo, vn, ed, gamma)


# ---- Example 6.3: the design with slewing -------------------------------------------------------

def slew_search(mos, L, ts, vod_final, g=G, fo=FO, vn=VN, ed=ED, gm_id=None, beta=None, gamma=None):
    """The two-dimensional search of Example 6.3 for one differential output swing. For every
    assumed beta (the book: 0.25 beta_max to beta_max in steps of 0.001) the circuit that meets noise
    and settling time is computed along gm/ID (CLtot from (6.15), X from (6.36), ID from (6.37)
    with the corrected signs, Cgs from gm and omega_Ti) and the gm/ID at which the beta that results
    equals the assumed one is the self-consistent design point (found by linear interpolation of the
    sign change, then evaluated there; the book takes the nearest grid point).

    gamma is the book's constant noise factor. Left out, it is the table's value at the design point
    of minimum current, found by iterating the search (a fixed point reached in two or three rounds)."""
    if gamma is not None:
        return _slew_search(mos, L, ts, vod_final, g, fo, vn, ed, gm_id, beta, float(gamma))
    value = float(gamma_n(mos, L, 20.0))
    for _ in range(12):
        search = _slew_search(mos, L, ts, vod_final, g, fo, vn, ed, gm_id, beta, value)
        i = slew_optimum(search)
        if i is None:
            return search
        new = float(gamma_n(mos, L, float(search["gm_id"][i])))
        if abs(new - value) < 1e-7:
            return search
        value = new
    return search


def _slew_search(mos, L, ts, vod_final, g, fo, vn, ed, gm_id, beta, gamma):
    at = condition(mos)
    bmax = 1 / (1 + g)
    gm_id = np.arange(5.0, 28.01, 0.01) if gm_id is None else gm_id
    beta = np.arange(0.25 * bmax, bmax + 1e-9, 0.001) if beta is None else beta
    wti = mos.lookup("GM_CGS", GM_ID=gm_id, L=L, **at)
    kt = kB * mos.TEMP

    def at_points(b, gid, wti_p):
        """Design quantities for beta b at gm/ID gid (arrays of one shape)."""
        cltot = 2 * kt * gamma / b / vn ** 2
        cftot = cltot / (fo * g + 1 - b)
        x = np.maximum(vod_final * b / 2 * gid, 1.0)
        ID = cltot / b / gid / ts * (x - 1 - np.log(ed * x))
        cgs = gid * ID / wti_p
        return cltot, cftot, x, ID, cftot / (cftot * (1 + g) + cgs)

    with np.errstate(invalid="ignore", divide="ignore"):
        b = beta[:, None]
        residual = at_points(b, gm_id[None, :], wti[None, :])[4] - b   # (beta grid, gm/ID grid)
        crossing = (residual[:, :-1] * residual[:, 1:] < 0)
        first = np.argmax(crossing, axis=1)
        rows = np.nonzero(crossing.any(axis=1))[0]
        r0 = residual[rows, first[rows]]
        r1 = residual[rows, first[rows] + 1]
        gid = gm_id[first[rows]] + (gm_id[first[rows] + 1] - gm_id[first[rows]]) * r0 / (r0 - r1)
        wti_p = mos.lookup("GM_CGS", GM_ID=gid, L=L, **at)
        cltot, cftot, x, ID, _ = at_points(beta[rows], gid, wti_p)

    out = {k: np.full(beta.shape, np.nan) for k in ("gm_id", "ID", "X", "CLtot", "CFtot", "wti")}
    out["gm_id"][rows], out["ID"][rows], out["X"][rows] = gid, ID, x
    out["CLtot"][rows], out["CFtot"][rows], out["wti"][rows] = cltot, cftot, wti_p
    out["beta"] = beta
    out["beta_rel"] = beta * (1 + g)
    out["gamma"] = gamma
    with np.errstate(invalid="ignore", divide="ignore"):
        out["slew_fraction"] = (out["X"] - 1) / (out["X"] - 1 - np.log(ed * out["X"]))
    return out


def slew_optimum(search):
    """Index of the minimum current of a search (None if it found no design)."""
    if not np.any(np.isfinite(search["ID"])):
        return None
    return int(np.nanargmin(search["ID"]))


def design_slewing(mos, L, ts, vod_final, g=G, fo=FO, vn=VN, ed=ED, search=None):
    """The design at the minimum current of the search, completed as in Example 6.2, with the
    slewing quantities of (6.30) to (6.36)."""
    search = slew_search(mos, L, ts, vod_final, g, fo, vn, ed) if search is None else search
    i = slew_optimum(search)
    if i is None or i in (0, len(search["ID"]) - 1) or float(search["gm_id"][i]) <= float(np.nanmin(search["gm_id"])) + 0.05:
        return None     # no design, or a minimum at the edge of the beta grid or of the swept gm/ID range: not a minimum
    at = condition(mos)
    gm_id, beta, ID = float(search["gm_id"][i]), float(search["beta"][i]), float(search["ID"][i])
    cltot, cftot = float(search["CLtot"][i]), float(search["CFtot"][i])
    gm = gm_id * ID
    jd = float(mos.lookup("ID_W", GM_ID=gm_id, L=L, **at))
    W = ID / jd

    def cap(name):
        return float(W * mos.lookup(name, GM_ID=gm_id, L=L, **at))

    cgd, cgs, cgg, cdd = cap("CGD_W"), cap("CGS_W"), cap("CGG_W"), cap("CDD_W")
    tau = cltot / (beta * gm)
    vod_lin = 2 * ID / (beta * gm)
    tslew = tau * (vod_final / vod_lin - 1) if vod_final > vod_lin else 0.0
    gm_gds = float(mos.lookup("GM_GDS", GM_ID=gm_id, L=L, **at))
    l0 = beta * gm_gds
    return {
        "VDSAT": float(mos.lookup("VDSAT", GM_ID=gm_id, L=L, **at)), "VT": float(mos.lookup("VT", GM_ID=gm_id, L=L, **at)),
        "L": L, "ts": ts, "vod_final": vod_final, "gm_id": gm_id, "beta": beta, "beta_rel": beta * (1 + g),
        "beta_max": 1 / (1 + g), "gamma": float(search["gamma"]), "CLtot": cltot, "CFtot": cftot,
        "gm": gm, "ID": ID, "JD": jd, "W": W, "ng": mos.fingers(W), "CS": g * cftot, "CL": fo * g * cftot,
        "Cgd": cgd, "CF": cftot - cgd, "Cgs": cgs, "Cgg": cgg, "Cdb": cdd - cgd, "Cdd": cdd,
        "VGS": float(mos.lookup_vgs(GM_ID=gm_id, L=L, **at)), "gm_gds": gm_gds, "L0": l0,
        "eps_s": -1 / l0, "eps_s_exact": -1 / (1 + l0),
        "X": float(search["X"][i]), "SR": 2 * ID / cltot, "tau": tau, "vod_lin": vod_lin, "tslew": tslew,
        "slew_fraction": tslew / ts, "fu": 1 / (2 * np.pi * tau), "fTi": float(f_ti(mos, L, gm_id)),
        "g": g, "fo": fo, "vn": vn, "ed": ed,
    }


def design_slewing_short_flow(mos, L, ts, vod_final, rel=0.75, budget=0.3, g=G, fo=FO, vn=VN, ed=ED, gamma=None):
    """The short flow of page 340: beta = 0.75 beta_max and a budget tslew/ts, then X from the budget,
    omega_u from (6.37), CLtot from the noise, gm from omega_u, omega_Ti from gm and Cgs, gm/ID by a lookup;
    the slewing fraction that the inversion level gives (6.36) replaces the budget until the two agree.
    gamma: the constant noise factor (left out: the table's at the inversion level found; it only scales
    the sizes, not the inversion level). Returns the design or None."""
    beta = rel / (1 + g)
    at = condition(mos)
    fraction = budget
    for _ in range(100):
        lo, hi = 1.0, 1e3      # X from (X-1)/(X-1-ln(ed X)) = fraction, by bisection
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            f = (mid - 1) / (mid - 1 - np.log(ed * mid))
            lo, hi = (mid, hi) if f < fraction else (lo, mid)
        x = 0.5 * (lo + hi)
        wu = (x - 1 - np.log(ed * x)) / ts
        wti = wu * (fo * g + 1 - beta) / (beta * (1 / beta - 1 - g))
        gm_id = float(mos.lookup("GM_ID", GM_CGS=wti, L=L, **at))
        if not np.isfinite(gm_id):
            return None
        x_actual = max(vod_final * beta / 2 * gm_id, 1.0)
        fraction_actual = (x_actual - 1) / (x_actual - 1 - np.log(ed * x_actual))
        if abs(fraction_actual - fraction) < 1e-7:
            break
        fraction = 0.5 * (fraction + fraction_actual)
    gamma = float(gamma_n(mos, L, gm_id)) if gamma is None else float(gamma)
    cltot = 2 * gamma * kB * mos.TEMP / (beta * vn ** 2)
    gm = cltot * wu / beta
    ID = gm / gm_id
    return {"gm_id": gm_id, "beta": beta, "beta_rel": rel, "ID": ID, "gm": gm, "CLtot": cltot,
            "W": ID / float(mos.lookup("ID_W", GM_ID=gm_id, L=L, **at)), "slew_fraction": fraction_actual, "X": x_actual, "gamma": gamma}


# ---- the other devices of Figure 6.2: tail and loads ---------------------------------------------------------

HEADROOM_MARGIN = 0.05     # V, what a bias device keeps between its VDS and its VDSAT
LOAD_GDS_FRACTION = 0.3    # the load's gds, as a fraction of the pair's: the share of the loop gain the load may take
ROLE_GM_ID = np.arange(2.0, 22.01, 0.05)
ROLE_MAX_L = 4e-6


def role_design(mos, role, d, vds=None):
    """The device that realizes an ideal current source of Figure 6.8 for the n-channel pair design d.
    role "tail": 2 ID with VDS = VTAIL; role "load": ID with VDS = VDD minus the output common mode (`vds`: another bias).
    The inversion level is the lowest the headroom allows (VDSAT <= VDS - HEADROOM_MARGIN: the smallest device, and
    for the load the lowest gm, hence the least noise and conductance added to the output). Length: the shortest of the
    device that keeps a load's gds below LOAD_GDS_FRACTION of the pair's (the tail: the shortest). None if the device
    has no such design."""
    if vds is None:
        vds = VTAIL if role == "tail" else VDD - (VTAIL + VDS)
    cur = 2 * d["ID"] if role == "tail" else d["ID"]
    gm1 = d["gm"]
    gds1 = gm1 / d["gm_gds"]
    sth1 = 4 * kB * mos.TEMP * d["gamma"] * gm1
    for L in mos.L[mos.L <= ROLE_MAX_L]:
        at = {"VDS": vds, "VSB": 0.0}
        vdsat = mos.lookup("VDSAT", GM_ID=ROLE_GM_ID, L=float(L), **at)
        ok = np.isfinite(vdsat) & (vdsat <= vds - HEADROOM_MARGIN)
        if not ok.any():
            continue
        g = float(ROLE_GM_ID[np.nonzero(ok)[0][0]])
        jd = float(mos.lookup("ID_W", GM_ID=g, L=float(L), **at))
        W = cur / jd
        gm = g * cur
        gds = gm / float(mos.lookup("GM_GDS", GM_ID=g, L=float(L), **at))
        sth = float(mos.lookup("STH_GM", GM_ID=g, L=float(L), **at)) * gm
        if role == "load" and gds / gds1 > LOAD_GDS_FRACTION:
            continue
        return {"role": role, "L": float(L), "gm_id": g, "ID": cur, "W": W, "ng": mos.fingers(W), "VDS": vds, "gm": gm, "gds": gds,
                "VDSAT": float(vdsat[np.nonzero(ok)[0][0]]), "VGS": float(mos.lookup_vgs(GM_ID=g, L=float(L), **at)),
                "noise_ratio": sth / sth1, "gds_ratio": gds / gds1, "cm_ratio": 2 * gm1 / gds,
                "Cdd": W * float(mos.lookup("CDD_W", GM_ID=g, L=float(L), **at)), "area": W * float(L)}
    return None


ROLE_DEVICES = {"load": ["sg13_lv_pmos", "sg13_lv_rf_pmos", "sg13_hv_pmos"], "tail": ["sg13_lv_nmos", "sg13_lv_rf_nmos", "sg13_hv_nmos"]}


# ---- the circuit as it is: what the book neglects --------------------------------------------------

def refined_model(mos, L, d, cgg_minus_cgd=None, load=None):
    """The small-signal circuit of Figure 6.3 completed with the drain junction capacitance, the
    gate-bulk capacitance and the output conductance, all from the tables at the design's bias. It
    solves exactly to one pole and one right-half-plane zero:
        vod/vsd = -(CS/Ctot) (gm - s CFt) / (gds + beta gm + s CLtot)
    with CFt = CF + Cgd, Ctot = CS + CFt + Cgs + Cgb, beta = CFt / Ctot, CLtot = CL + Cdb + (1 - beta) CFt.
    Returns its quantities (SI)."""
    at = condition(mos, d)
    W, gm_id = d["W"], d["gm_id"]
    cgg = W * float(mos.lookup("CGG_W", GM_ID=gm_id, L=L, **at))
    cgd = W * float(mos.lookup("CGD_W", GM_ID=gm_id, L=L, **at))
    cdd = W * float(mos.lookup("CDD_W", GM_ID=gm_id, L=L, **at))
    gds = d["gm"] / float(mos.lookup("GM_GDS", GM_ID=gm_id, L=L, **at))
    return refined_from_elements(d["gm"], gds, cgg, cgd, cdd, d["CS"], d["CF"], d["CL"], d["gamma"], mos.TEMP, load)


def refined_from_elements(gm, gds, cgg, cgd, cdd, cs, cf, cl, gamma, temperature, load=None):
    """`refined_model` for given element values (the PSP operating point of a simulation, or the tables). `load`: the
    loads as transistors, {"gds": their output conductance, "cdd": their drain capacitance, "sth_ratio": the thermal noise
    of a load's drain current relative to that of an input device}: they add to the output node, which the ideal current sources do not."""
    gds_l, cdd_l, noise_l = (load["gds"], load["cdd"], load["sth_ratio"]) if load else (0.0, 0.0, 0.0)
    cg0 = cgg - cgd                     # gate capacitance to the source and the bulk
    cft = cf + cgd
    ctot = cs + cft + cg0
    beta = cft / ctot
    co0 = cl + (cdd - cgd) + cdd_l      # the output node's own capacitance: load, drain junction, the load transistors' drain capacitance
    cltot = co0 + (1 - beta) * cft
    gds_t = gds + gds_l                 # the output conductance at the node
    gt = gds_t + beta * gm
    l0 = beta * gm / gds_t
    a0 = cs / cft * l0 / (1 + l0)
    wp = gt / cltot
    wz = gm / cft
    v2 = 2 * gamma * kB * temperature / (beta * cltot) * l0 / (1 + l0) * (1 + noise_l)
    tau = 1 / wp
    ts_factor = 1 + 1 / (wz * tau)
    return {"beta": beta, "CFt": cft, "Ctot": ctot, "CLtot": cltot, "L0": l0, "A0": a0, "gain_error": -1 / (1 + l0), "gm": gm, "gt": gt,
            "fu_loop_exact": wp / (2 * np.pi) * float(np.sqrt((l0 - 1) / (l0 + 1))) if l0 > 1 else float("nan"),
            "fp": wp / (2 * np.pi), "fz": wz / (2 * np.pi), "fu_loop": beta * gm / cltot / (2 * np.pi),
            "noise": float(np.sqrt(v2)), "tau": tau, "ts_factor": ts_factor, "G": cs / cft}


def refined_settling_time(model, ed=ED):
    """Time at which the step response of the refined model stays within ed of its final value:
    the response is vf (1 - (1 + 1/(wz tau)) exp(-t/tau))."""
    return model["tau"] * np.log(model["ts_factor"] / ed)


# ---- netlist of Figure 6.8 -------------------------------------------------------------------------

T_STEP = 1e-9      # s, instant of the input step (the book applies it at 1 ns)
T_RISE = 5e-12     # s, rise time of the input step


def bias_voltages(mos, d):
    """Source (tail node), gate bias and output common mode of the pair, V. A design may name its own tail node `vs` and
    output common mode `vocm` (n-channel pairs); the book's are VTAIL and VTAIL + VDS."""
    if is_n(mos):
        s = d.get("vs", VTAIL)
        return {"s": s, "vb": s + d["VGS"], "vocm": d.get("vocm", s + VDS)}
    s = VDD - VTAIL
    return {"s": s, "vb": s - d["VGS"], "vocm": s - VDS}


def circuit(mos, d, vstep=0.01, noisy_bias=False, sense=False, real=None):
    """Figure 6.8 as netlist lines: the input pair M1A and M1B with CS, CF, CL, 50 Mohm gate bias, an
    ideal tail current source 2 ID and ideal load current sources of ID each with an ideal common-mode
    feedback that sets the output common mode. The differential input is a step of `vstep` volts
    whose sign makes the output step positive (the stage inverts), preceded by a DC level that the
    CS capacitors block."""
    n = is_n(mos)
    v = bias_voltages(mos, d)
    if real is not None:
        v["vb"] = real["vb"]
    bulk = "0" if n else "s"
    cm = "(V(op)+V(om))/2"
    rbias = f"{R_BIAS:g}" + ("" if noisy_bias else " noisy=0")
    da, db = ("opd", "omd") if sense else ("op", "om")   # sense: zero-volt sources VMA, VMB in the drains carry their currents out
    lines = [
        mos.instance("M1A", da, "ip", "s", bulk, W=d["W"], L=d["L"]),
        mos.instance("M1B", db, "im", "s", bulk, W=d["W"], L=d["L"]),
        f"VDD vdd 0 {VDD}",
        f"VOCM vocm 0 {v['vocm']:.6g}",
    ]
    if sense:
        lines += ["VMA op opd 0", "VMB om omd 0"]
    if real is not None:
        tail_mos, tail, load_mos, load = real["tail_mos"], real["tail"], real["load_mos"], real["load"]
        lines += [tail_mos.instance("MT", "s", "vgt", "0", "0", W=tail["W"], L=tail["L"]), f"VGT vgt 0 {real['vgt']:.6g}"]
        if real.get("ideal_loads"):       # the tail as a transistor, the loads as the book's ideal sources (to separate what each adds)
            lines += [f"BLA vdd op I = {d['ID']:.9g} + {CM_GAIN:g}*(V(vocm) - {cm})", f"BLB vdd om I = {d['ID']:.9g} + {CM_GAIN:g}*(V(vocm) - {cm})"]
        else:
            lines += [load_mos.instance("MLA", "op", "vgl", "vdd", "vdd", W=load["W"], L=load["L"]),
                      load_mos.instance("MLB", "om", "vgl", "vdd", "vdd", W=load["W"], L=load["L"]),
                      f"VGL vgl 0 {real['vgl']:.6g}",
                      # the book's ideal common-mode feedback of the ideal-source circuit, in parallel with the load transistors: a current into
                      # both outputs that holds their average at vocm; the load gates are fixed biases (no gate loop to keep stable)
                      f"BCA vdd op I = {CM_GAIN:g}*(V(vocm) - {cm})", f"BCB vdd om I = {CM_GAIN:g}*(V(vocm) - {cm})"]
        lines += [f".nodeset v(op)={v['vocm']:.4g} v(om)={v['vocm']:.4g} v(s)={v['s']:.4g}"]
    elif n:
        lines += [f"ITAIL s 0 DC {2 * d['ID']:.9g}",
                  f"BLA vdd op I = {d['ID']:.9g} + {CM_GAIN:g}*(V(vocm) - {cm})",
                  f"BLB vdd om I = {d['ID']:.9g} + {CM_GAIN:g}*(V(vocm) - {cm})"]
    else:
        lines += [f"ITAIL vdd s DC {2 * d['ID']:.9g}",
                  f"BLA op 0 I = {d['ID']:.9g} + {CM_GAIN:g}*({cm} - V(vocm))",
                  f"BLB om 0 I = {d['ID']:.9g} + {CM_GAIN:g}*({cm} - V(vocm))"]
    lines += [
        f"CLA op 0 {d['CL']:.9g}", f"CLB om 0 {d['CL']:.9g}",
        f"CFA op ip {d['CF']:.9g}", f"CFB om im {d['CF']:.9g}",
        f"CSA sp ip {d['CS']:.9g}", f"CSB sm im {d['CS']:.9g}",
        f"RGA ip vb {rbias}", f"RGB im vb {rbias}",
        f"VB vb 0 {v['vb']:.6g}",
        f"VSP sp 0 DC {v['vb']:.6g} AC 0.5 PWL(0 {v['vb']:.6g} {T_STEP:g} {v['vb']:.6g} {T_STEP + T_RISE:g} {v['vb'] - vstep / 2:.9g})",
        f"VSM sm 0 DC {v['vb']:.6g} AC -0.5 PWL(0 {v['vb']:.6g} {T_STEP:g} {v['vb']:.6g} {T_STEP + T_RISE:g} {v['vb'] + vstep / 2:.9g})",
    ]
    return lines


def _devices(mos, real):
    return (mos, real["tail_mos"], real["load_mos"]) if real is not None else (mos,)


def simulate_frequency(name, mos, d, f_noise=(1e3, 1e12), f_ac=(1e5, 1e12), real=None):
    """Operating point, closed-loop AC response and output noise of Figure 6.8. Returns the Result.
    `real`: the tail and the loads as transistors (see `real_bias`)."""
    extra = [] if real is None else [*spice.operating_point("MT", real["tail_mos"]), *([] if real.get("ideal_loads") else spice.operating_point("MLA", real["load_mos"]))]
    deck = [f"* {name}: the basic OTA of Figure 6.8", *tech.header(*_devices(mos, real)), *circuit(mos, d, real=real),
            ".control", "op", "print v(s) v(op) v(om) v(ip) v(im) v(vb)", *spice.operating_point("M1A", mos), *extra,
            # shot noise densities of the model's gate currents (A^2/Hz), for the noise below the band of interest
            f"let m1a_sigs = @{mos.probe('M1A')}[sigs]", "print m1a_sigs", f"let m1a_sigd = @{mos.probe('M1A')}[sigd]", "print m1a_sigd",
            f"ac dec 50 {f_ac[0]:g} {f_ac[1]:g}", f"write {name}_ac.raw v(op) v(om)",
            f"noise v(op,om) VSP dec 25 {f_noise[0]:g} {f_noise[1]:g}",
            "setplot noise1", f"write {name}_noise.raw noise1.onoise_spectrum",
            ".endc", ".end"]
    return spice.run(name, deck)


def channel_currents(mos, raw):
    """Channel currents of M1A and M1B (A, magnitudes) from the raw file of a `sense` step simulation."""
    return (np.abs(raw[f"i(@{mos.probe('M1A')}[ids])"].real), np.abs(raw[f"i(@{mos.probe('M1B')}[ids])"].real))


def simulate_step(name, mos, d, vstep, stop=4e-9, step=2e-12, sense=False, reltol=1e-5, real=None, extra=()):
    """Transient response of Figure 6.8 to a differential input step of `vstep` volts at 1 ns. With
    `sense` the currents of M1A and M1B are written too: those through the drain terminals (i(vma), i(vmb); they include
    the displacement currents of Cgd and Cdb) and the channel currents of the model (`channel_currents`). `extra`: more
    vectors to save and write (for instance the saturation voltages @<probe>[vdss])."""
    vectors = "v(op) v(om) v(ip) v(im) v(s)"
    if sense:
        vectors += f" i(vma) i(vmb) @{mos.probe('M1A')}[ids] @{mos.probe('M1B')}[ids]"
    if extra:
        vectors += " " + " ".join(extra)
    deck = [f"* {name}: step response of the basic OTA", *tech.header(*_devices(mos, real)), *circuit(mos, d, vstep=vstep, sense=sense, real=real),
            f".options reltol={reltol:g} abstol=1e-13 vntol=1e-9",
            ".control", "op", "print v(s) v(op) v(om)", f"save {vectors}",
            f"tran {step:g} {stop:g} 0 {step:g}",
            f"write {name}_tran.raw {vectors}",
            ".endc", ".end"]
    return spice.run(name, deck)


def real_bias(name, mos, d, tail_mos, tail, load_mos, load, iterations=8):
    """DC solution of Figure 6.8 with the tail and the loads as transistors: the tail gate voltage that gives the
    tail 2 ID and the gate bias of the pair that puts the tail node at its design value (Newton iteration on two operating
    points). The load gates are fixed at the lookups' bias; the ideal common-mode feedback supplies what their current lacks
    of ID (a fraction of a percent). Returns the `real` dict that `circuit` takes."""
    v0 = bias_voltages(mos, d)
    real = {"tail_mos": tail_mos, "tail": tail, "load_mos": load_mos, "load": load, "vgt": tail["VGS"], "vb": v0["vb"],
            "vgl": VDD - load["VGS"]}

    def residual(vgt, vb):
        trial = dict(real, vgt=vgt, vb=vb)
        deck = [f"* {name}: DC bias", *tech.header(mos, tail_mos, load_mos), *circuit(mos, d, real=trial), ".control", "op",
                "print v(s) v(op) v(om)", *spice.operating_point("MT", tail_mos, ["id"]), *spice.operating_point("MLA", load_mos, ["id"]), ".endc", ".end"]
        r = spice.run(name, deck)
        return np.array([(r["mt_id"] - 2 * d["ID"]) / d["ID"], (r["v(s)"] - v0["s"]) / 0.01]), r

    x = np.array([real["vgt"], real["vb"]])
    for _ in range(iterations):
        f0, r = residual(*x)
        if np.all(np.abs(f0) < 1e-4):
            break
        jac = np.empty((2, 2))
        for k in range(2):
            dx = np.zeros(2)
            dx[k] = 1e-3
            jac[:, k] = (residual(*(x + dx))[0] - f0) / 1e-3
        x = x - np.linalg.solve(jac, f0)
        real["vgt"], real["vb"] = float(x[0]), float(x[1])
    real["vgt"], real["vb"] = float(x[0]), float(x[1])
    return real


def step_to_output(name, mos, d, vod_final, vstep0, tolerance=1e-4, stop=4e-9, sense=False, real=None):
    """The differential input step that makes the final output step `vod_final` (the book sizes the input
    "to yield an 800 mV output step"): secant iteration on the amplitude. Returns (vstep, Result)."""
    def final(vstep):
        r = simulate_step(name, mos, d, vstep, stop=stop, sense=sense, real=real)
        raw = r.raw(f"{name}_tran.raw")
        return float((raw["v(op)"] - raw["v(om)"]).real[-1]), r

    x0 = vstep0
    f0, r0 = final(x0)
    x1 = x0 * vod_final / f0
    f1, r1 = final(x1)
    for _ in range(6):
        if abs(f1 / vod_final - 1) < tolerance:
            return x1, r1
        x2 = x1 + (vod_final - f1) * (x1 - x0) / (f1 - f0)
        x0, f0, x1 = x1, f1, x2
        f1, r1 = final(x1)
    return x1, r1


def small_signal_lines(op, d, prefix=""):
    """Figure 6.3 as netlist lines for the half circuit, from a simulation's operating point `op`
    (a Result with the values of `spice.operating_point("M1A")`): the closed-loop network and, in a
    second copy, the same network with the transconductor replaced by a test current source, to measure
    the loop gain as a return ratio."""
    gm, gds, cgg, cgd, cdd = op["m1a_gm"], op["m1a_gds"], op["m1a_cgg"], op["m1a_cgd"], op["m1a_cdd"]
    common = lambda p, g_, o: [  # noqa: E731
        f"CS{p} vs{p} {g_} {d['CS']:.9g}", f"CF{p} {o} {g_} {d['CF']:.9g}",
        f"CGS{p} {g_} 0 {cgg - cgd:.9g}", f"CGD{p} {g_} {o} {cgd:.9g}",
        f"RDS{p} {o} 0 {1 / gds:.9g}", f"CDB{p} {o} 0 {cdd - cgd:.9g}", f"CL{p} {o} 0 {d['CL']:.9g}"]
    return [
        "VS1 vs1 0 AC 1", *common("1", "g1", "o1"), f"GM1 o1 0 g1 0 {gm:.9g}",
        "VS2 vs2 0 AC 0", *common("2", "g2", "o2"), "ITEST o2 0 AC 1",
    ]


def simulate_loop(name, op, d, f=(1e5, 1e12)):
    """AC analysis of the small-signal circuit: closed-loop gain v(o1)/vs and the loop gain
    T = -gm v(g2) / itest of the same circuit with the transconductor replaced by a test source."""
    deck = [f"* {name}: small-signal model of Figure 6.3 at the operating point of the simulation",
            *small_signal_lines(op, d), ".control", f"ac dec 50 {f[0]:g} {f[1]:g}",
            f"write {name}.raw v(o1) v(g2)", ".endc", ".end"]
    result = spice.run(name, deck)
    raw = result.raw(f"{name}.raw")
    return raw["frequency"].real, raw["v(o1)"], -op["m1a_gm"] * raw["v(g2)"]


# ---- analysis of simulations ----------------------------------------------------------------------

def crossing(x, y, level, rising=False):
    """First x at which y crosses `level` (linear interpolation between samples; NaN if it never does)."""
    s = np.sign(y - level)
    idx = np.nonzero((s[:-1] * s[1:] < 0) & ((y[1:] > y[:-1]) if rising else (y[1:] < y[:-1])))[0]
    if len(idx) == 0:
        return float("nan")
    i = idx[0]
    return float(x[i] + (level - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))


def closed_loop_bandwidth(f, h):
    """-3 dB frequency of |h| (log-frequency interpolation) and its low-frequency level (average of the
    first decade above the high-pass corner of the 50 Mohm bias, as given by f >= 1e6)."""
    mag = np.abs(h)
    a0 = float(np.mean(mag[(f >= 1e6) & (f <= 1e7)]))
    fc = np.exp(crossing(np.log(f), mag, a0 / np.sqrt(2)))
    return a0, float(fc)


def fit_pole_zero(f, h, f_max):
    """Fit h = -A0 (1 - s/z) / (1 - s/p) (the book's (6.2)) to a response below f_max: returns
    A0, fp (Hz, the pole's magnitude) and fz (Hz, the right-half-plane zero)."""
    from scipy.optimize import least_squares
    m = (f >= 1e6) & (f <= f_max)
    s = 2j * np.pi * f[m]
    a0_guess = float(np.abs(h[m][0]))
    sign = -1.0 if np.real(h[m][0]) < 0 else 1.0

    def model(p):
        a0, fp, fz = p
        return sign * a0 * (1 - s / (2 * np.pi * fz)) / (1 + s / (2 * np.pi * fp))

    def residual(p):
        e = (model(p) - h[m]) / np.abs(h[m])
        return np.concatenate([e.real, e.imag])

    fit = least_squares(residual, [a0_guess, 1.1e9, 1e10], x_scale=[a0_guess, 1e9, 1e10])
    return tuple(float(v) for v in fit.x)


def integrate_noise(f, s, f_low, f_high=None):
    """Integrated rms noise of a spectral density (V/sqrt(Hz)) from f_low (to f_high or the end): V."""
    m = (f >= f_low) & ((f <= f_high) if f_high else True)
    return float(np.sqrt(np.trapezoid(s[m] ** 2, f[m])))


def running_noise(f, s, f_low):
    """Running integral of the noise power from f_low, as rms voltage (V), on the frequency points above f_low."""
    m = f >= f_low
    ff, ss = f[m], s[m] ** 2
    power = np.concatenate([[0.0], np.cumsum(0.5 * (ss[1:] + ss[:-1]) * np.diff(ff))])
    return ff, np.sqrt(power)


def settling_time(t, v, ed=ED, t_step=T_STEP + T_RISE / 2):
    """From a step response: the final value, the static gain error's output level, and the time from the
    step until the error |v - vf| / |vf - v0| stays below ed (NaN if it never does)."""
    v0 = float(v[np.searchsorted(t, T_STEP) - 1])
    vf = float(v[-1])
    err = np.abs(v - vf) / abs(vf - v0)
    late = np.nonzero(err > ed)[0]
    if len(late) == 0 or late[-1] + 1 >= len(t):
        return v0, vf, err, float("nan")
    i = late[-1]
    t_cross = t[i] + (t[i + 1] - t[i]) * (err[i] - ed) / (err[i] - err[i + 1]) if err[i] != err[i + 1] else t[i]
    return v0, vf, err, float(t_cross - t_step)


def slope_between(t, v, lo, hi):
    """Average slope of v between the instants it first crosses the levels lo and hi (V/s)."""
    t_lo = crossing(t, v, lo, rising=True)
    t_hi = crossing(t, v, hi, rising=True)
    return (hi - lo) / (t_hi - t_lo), t_lo, t_hi


# ---- plotting style of Figures 6.5 to 6.7 and 6.13 ---------------------------------------------------

STYLES = [("-", 2.4), ("-", 1.2), ("--", 1.4), ("-.", 1.4)]   # the book's: thick, thin, dashed, dash-dot
COLORS = ["#1f4e79", "#c55a11", "#548235", "#7030a0"]


# ---- the circuit with transistors for the tail and the loads: designs per ampere, the table-driven transient ----------------
# Everything of the circuit scales with the pair's current at given inversion levels, ratios of capacitors and the shape of the
# loops: so a "shape" (inversion levels, feedback factor, the load and tail devices' lengths and inversion levels) is evaluated per
# ampere, and the current that meets the noise specification scales it to size.

ROLE_GM_MAX = 22.0          # S/A, the weakest inversion a bias device is designed at (VDSAT of the tables hardly falls beyond it)


def per_current(mos, L, gm_id, vds, vsb=0.0):
    """What a device brings per ampere of drain current at inversion levels `gm_id` (an array or a number), length L and bias
    (`vds`, `vsb`): width (m/A), capacitances (F/A), gm and gds (S/A), the thermal noise density of its drain current (A^2/Hz per A),
    VDSAT and VGS (V), all from the tables."""
    gm_id = np.atleast_1d(np.asarray(gm_id, dtype=float))
    at = {"L": L, "VDS": vds, "VSB": vsb}

    def look(name):
        return np.asarray(mos.lookup(name, GM_ID=gm_id, **at), dtype=float)

    jd = look("ID_W")
    gm_gds = look("GM_GDS")
    sth_gm = look("STH_GM")
    return {"gm_id": gm_id, "JD": jd, "W": 1 / jd, "cgg": look("CGG_W") / jd, "cgs": look("CGS_W") / jd, "cgd": look("CGD_W") / jd,
            "cdd": look("CDD_W") / jd, "css": look("CSS_W") / jd, "gm": gm_id, "gm_gds": gm_gds, "gds": gm_id / gm_gds,
            "gamma": sth_gm / (4 * kB * mos.TEMP), "sth": sth_gm * gm_id, "vdsat": look("VDSAT"), "vgs": look("VGS")}


@functools.lru_cache(maxsize=512)
def per_current_at(mos, L, gm_id, vds, vsb=0.0):
    """`per_current` at one inversion level, as numbers (cached: the design searches ask for the same device many times)."""
    return {k: float(v[0]) for k, v in per_current(mos, L, gm_id, vds, vsb).items()}


def lowest_inversion(mos, L, vds, limit, vdsat_at=None):
    """The strongest inversion (lowest gm/ID of ROLE_GM_ID up to ROLE_GM_MAX) at which a device of length L, designed at VDS = vds, has
    a VDSAT of at most `limit` (VDSAT read at VDS = vdsat_at, the lowest drain-source voltage it will see; default vds). None where even
    the weakest inversion exceeds it."""
    g = ROLE_GM_ID[ROLE_GM_ID <= ROLE_GM_MAX]
    v = mos.lookup("VDSAT", GM_ID=g, L=L, VDS=vds if vdsat_at is None else vdsat_at, VSB=0.0)
    ok = np.isfinite(v) & (v <= limit)
    return float(g[np.nonzero(ok)[0][0]]) if ok.any() else None


def role_at(mos, role, current, vds, L, gm_id, pair=None):
    """The tail ("tail") or load ("load") device of length L at inversion level gm_id carrying `current` at VDS = vds: the keys of
    `role_design`. `pair` ({"gm", "gds", "sth"} of one input device) adds the ratios of the report tables."""
    p = per_current_at(mos, float(L), float(gm_id), float(vds))
    W = current * p["W"]
    gm = p["gm"] * current
    gds = p["gds"] * current
    out = {"role": role, "L": float(L), "gm_id": float(gm_id), "ID": current, "W": W, "ng": mos.fingers(W), "VDS": vds, "gm": gm, "gds": gds,
           "VDSAT": p["vdsat"], "VGS": p["vgs"], "sth": p["sth"] * current, "Cdd": W * p["cdd"] * p["JD"], "area": W * float(L)}
    if pair is not None:
        out.update({"noise_ratio": out["sth"] / pair["sth"], "gds_ratio": gds / pair["gds"], "cm_ratio": 2 * pair["gm"] / gds})
    return out


def headroom_plan(vs, vocm, swing, margin=HEADROOM_MARGIN):
    """The voltages the saturation of the three roles is judged at for a final differential output step `swing` around the common
    mode `vocm` with the tail node at `vs`: the highest output vocm + swing/2 leaves the loads vsd_min, the lowest output leaves the
    pair vds_min; a role needs its VDSAT plus `margin` below that."""
    return {"vs": vs, "vocm": vocm, "swing": swing, "vsd": VDD - vocm, "vsd_min": VDD - vocm - swing / 2, "vds_min": vocm - swing / 2 - vs,
            "margin": margin, "load_vdsat_max": VDD - vocm - swing / 2 - margin}


def room_for_loads(vs, swing, pair_vdsat, margin=HEADROOM_MARGIN):
    """The plan that gives the loads all the room: the output common mode at which the pair keeps exactly VDSAT + margin at the lowest
    output, so that the loads get what is left above the highest one."""
    return headroom_plan(vs, vs + swing / 2 + pair_vdsat + margin, swing, margin)


@functools.lru_cache(maxsize=32)
def _id_interpolator(mos, L, vsb):
    """The table's drain current of the reference device on a fine (VGS, VDS[, VSB]) grid, for IdTable (kept: a design search builds the
    same device at many widths)."""
    from scipy.interpolate import RegularGridInterpolator
    vgs = np.arange(0.0, 0.9 + 1e-6, 0.005)
    vds = np.arange(0.0, VDD + 1e-6, 0.0125)
    if vsb is None:
        i = mos.lookup("ID", VGS=vgs[:, None], VDS=vds[None, :], VSB=0.0, L=L)
        return RegularGridInterpolator((vgs, vds), i, bounds_error=False, fill_value=None)
    axis = np.asarray(vsb, dtype=float)
    i = mos.lookup("ID", VGS=vgs[:, None, None], VDS=vds[None, :, None], VSB=axis[None, None, :], L=L)
    return RegularGridInterpolator((vgs, vds, axis), i, bounds_error=False, fill_value=None)


class IdTable:
    """Drain current (A) of a device W wide and L long as a function of (VGS, VDS[, VSB]) in magnitudes, read from its lookup table on a
    fine grid and interpolated linearly (a 2-D table at VSB = 0 if no `vsb` axis, a tuple of bulk voltages, is given)."""

    def __init__(self, mos, W, L, vsb=None):
        self.f = _id_interpolator(mos, float(L), vsb)
        self.scale = W / mos.W
        self.vsb = vsb is not None

    def __call__(self, vgs, vds, vsb=0.0):
        """The current at bias point(s) (numbers, or arrays that broadcast: the result then has their shape)."""
        v = np.broadcast_arrays(np.asarray(vgs, dtype=float), np.asarray(vds, dtype=float), np.asarray(vsb, dtype=float))
        points = np.stack(v if self.vsb else v[:2], axis=-1)
        out = self.scale * self.f(points.reshape(-1, points.shape[-1])).reshape(points.shape[:-1])
        return float(out) if out.ndim == 0 else out


class TableOta:
    """The basic OTA of Figure 6.8 as a nonlinear circuit of five nodes (the two gates, the two outputs, the tail node) whose currents come from
    the lookup tables (drain current as a function of VGS, VDS and VSB) and whose capacitances are the tables' small-signal values at the
    operating point: the exact large-signal analysis of what the tables hold, solved in Python. The tail and the loads are ideal sources
    (real=None) or transistors with fixed gate bias (`real`: tail_mos, tail, load_mos, load, as for `circuit`); the common-mode feedback is
    the ideal one of `circuit` (a current CM_GAIN (vocm - common mode) into both outputs). Starts from the DC state of the design d
    (its tail node and output common mode) and applies the input step of `circuit` at T_STEP."""

    def __init__(self, mos, d, real=None, cm_gain=CM_GAIN):
        v = bias_voltages(mos, d)
        self.d, self.cm_gain = d, cm_gain
        self.vs0, self.vocm, self.vb = v["s"], v["vocm"], v["vb"]
        W, L = d["W"], d["L"]
        at = condition(mos, d)
        p = per_current_at(mos, L, d["gm_id"], at["VDS"], at["VSB"])
        width = lambda key: W * p[key] * p["JD"]  # noqa: E731  (a capacitance per metre of width times the width)
        cgs, cgd, cgg, cdd, css = width("cgs"), width("cgd"), width("cgg"), width("cdd"), width("css")
        cgb, cdb, csb = cgg - cgs - cgd, cdd - cgd, css - cgs
        self.pair = IdTable(mos, W, L, vsb=PAIR_VSB)
        M = np.zeros((5, 5))

        def add(i, j, c):
            M[i, i] += c
            if j is not None:
                M[j, j] += c
                M[i, j] -= c
                M[j, i] -= c

        for g_, o_ in ((0, 2), (1, 3)):
            add(g_, None, d["CS"])             # CS to the driven input node (the driven part enters through b)
            add(g_, o_, d["CF"] + cgd)
            add(g_, 4, cgs)
            add(g_, None, cgb)
            add(o_, None, d["CL"] + cdb)
            add(4, None, csb)
        self.real = real
        if real is not None:
            self.tail = IdTable(real["tail_mos"], real["tail"]["W"], real["tail"]["L"])
            self.load = IdTable(real["load_mos"], real["load"]["W"], real["load"]["L"])
            self.vgt, self.vgl = real["tail"]["VGS"], VDD - real["load"]["VGS"]
            add(4, None, real["tail"]["Cdd"])
            add(2, None, real["load"]["Cdd"])
            add(3, None, real["load"]["Cdd"])
        self.M_inv = np.linalg.inv(M)
        self.b = np.zeros((5, 2))
        self.b[0, 0] = self.b[1, 1] = d["CS"]
        self.x0 = np.array([self.vb, self.vb, self.vocm, self.vocm, self.vs0])
        self.f0 = self.currents(self.x0)

    def currents(self, x):
        """Net current leaving each node through the devices (A): the DC state of the design is where they cancel."""
        vga, vgb, voa, vob, vs = x
        ia, ib = self.pair(np.array([vga, vgb]) - vs, np.array([voa, vob]) - vs, vs)
        cm = self.cm_gain * (self.vocm - 0.5 * (voa + vob))
        if self.real is None:
            it, ila, ilb = 2 * self.d["ID"], self.d["ID"] + cm, self.d["ID"] + cm
        else:
            it = self.tail(self.vgt, vs)
            ila, ilb = self.load(VDD - self.vgl, VDD - np.array([voa, vob])) + cm
        return np.array([0.0, 0.0, ia - ila, ib - ilb, it - ia - ib])

    def channel_currents(self, x):
        """The drain currents of the two input devices for states x (rows)."""
        return np.stack([self.pair(x[:, 0] - x[:, 4], x[:, 2] - x[:, 4], x[:, 4]), self.pair(x[:, 1] - x[:, 4], x[:, 3] - x[:, 4], x[:, 4])], axis=1)

    def step(self, vstep, stop=4e-9, dt=2e-12, rtol=1e-6):
        """The response to the differential input step of `circuit` (the output step is positive for a positive `vstep`): a dict with the
        time `t`, the outputs `vop`, `vom` and the tail node `vs` on a grid of dt, and the channel currents `ia`, `ib` of the input devices."""
        from scipy.integrate import solve_ivp
        udot = np.array([-vstep / 2 / T_RISE, vstep / 2 / T_RISE])

        def rhs(t, x, u):
            return self.M_inv @ (-(self.currents(x) - self.f0) + self.b @ u)

        ramp = solve_ivp(rhs, (T_STEP, T_STEP + T_RISE), self.x0, args=(udot,), method="LSODA", rtol=rtol, atol=1e-10, dense_output=True)
        rest = solve_ivp(rhs, (T_STEP + T_RISE, stop), ramp.y[:, -1], args=(np.zeros(2),), method="LSODA", rtol=rtol, atol=1e-10,
                         dense_output=True, max_step=2e-11)
        t = np.arange(0.0, stop + dt / 2, dt)
        x = np.empty((len(t), 5))
        before, during = t <= T_STEP, (t > T_STEP) & (t <= T_STEP + T_RISE)
        x[before] = self.x0
        x[during] = ramp.sol(t[during]).T
        after = ~(before | during)
        x[after] = rest.sol(t[after]).T
        ia = self.channel_currents(x)
        return {"t": t, "x": x, "vop": x[:, 2], "vom": x[:, 3], "vs": x[:, 4], "ia": ia[:, 0], "ib": ia[:, 1], "nfev": ramp.nfev + rest.nfev}


def ode_settling(mos, d, real, swing, a0, ed=ED, tolerance=0.005):
    """The table-driven step response of the design for an input step that gives the final output step `swing` (the small-signal gain
    `a0` makes the first guess, one correction follows if the final value is off by more than `tolerance`): the step, the response and the
    0.1 % settling time of its differential output. Returns a dict (vstep, t, vod, vf, ts, response)."""
    ota = TableOta(mos, d, real)
    vstep = swing / a0
    for _ in range(2):
        r = ota.step(vstep)
        vod = r["vop"] - r["vom"]
        v0, vf, err, ts = settling_time(r["t"], vod, ed)
        if abs(vf / swing - 1) < tolerance:
            break
        vstep *= swing / vf
    return {"vstep": vstep, "t": r["t"], "vod": vod, "vf": vf, "v0": v0, "ts": ts, "response": r, "model": ota}


PAIR_VSB = tuple(float(v) for v in np.arange(0.0, 0.4001, 0.025))   # bulk voltages of the pair's current table


def load_per_current(load_spec, vocm):
    """The loads of `load_spec` ((mos, L, gm/ID) of the p-channel device) at the output common mode `vocm`, per ampere of load current:
    {"gds", "cdd", "sth"} (S, F and A^2/Hz per A), the form `loop_shape` takes."""
    mos, L, g = load_spec
    p = per_current(mos, L, g, VDD - vocm)
    return {"gds": float(p["gds"][0]), "cdd": float(p["cdd"][0]), "sth": float(p["sth"][0])}


def loop_shape(pair, beta, load=None, gain=G, fo=FO, vn=VN):
    """The refined closed loop of the basic OTA per ampere of the pair's drain current, for inversion levels (`pair`, from `per_current`)
    and feedback factors `beta` (arrays that broadcast): the capacitors (CFt = CF + Cgd, CS = G CFt, CL = FO CS), the pole, zero and
    -3 dB frequency of vod/vsd = -(CS/Ctot)(gm - s CFt)/(gds + gds,load + beta gm + s CLtot), the static gain, and the current at which the
    integrated output noise (the pair's and the loads' thermal noise through the same pole) is `vn`. `load`: {"gds", "cdd", "sth"} per
    ampere of load current (the same current as the pair's), or None for the ideal sources."""
    gm = pair["gm"]
    cg0 = pair["cgg"] - pair["cgd"]
    cdb = pair["cdd"] - pair["cgd"]
    gds_l, cdd_l, sth_l = (load["gds"], load["cdd"], load["sth"]) if load else (0.0, 0.0, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cft = beta * cg0 / (1 - (1 + gain) * beta)
        cs = gain * cft
        cl = fo * cs
        cltot = cl + cdb + cdd_l + (1 - beta) * cft
        gds_t = pair["gds"] + gds_l
        gt = gds_t + beta * gm
        wp = gt / cltot
        wz = gm / cft
        root = 1 - 2 * (wp / wz) ** 2
        wc = np.where(root > 0, wp / np.sqrt(np.where(root > 0, root, 1.0)), np.nan)
        l0 = beta * gm / gds_t
        return {"CFt": cft, "CS": cs, "CL": cl, "CLtot": cltot, "gt": gt, "fp": wp / (2 * np.pi), "fz": wz / (2 * np.pi), "fc": wc / (2 * np.pi),
                "L0": l0, "A0": cs / cft * l0 / (1 + l0), "id_noise": (pair["sth"] + sth_l) / (2 * gt * cltot * vn ** 2)}


def solve_bandwidth(pair, load, fu, gain=G, fo=FO, vn=VN, n=4000):
    """For every inversion level of `pair`: the feedback factor at which the refined closed-loop -3 dB frequency is `fu` (the largest of
    the roots: the one that needs the least current) and the current that meets the noise specification there. NaN where fu is out of
    reach. Returns {"beta", "ID"}."""
    g = pair["gm_id"]
    beta = np.linspace(1e-3, (1 - 1e-6) / (1 + gain), n)[:, None]
    shape = loop_shape({k: (v[None, :] if isinstance(v, np.ndarray) else v) for k, v in pair.items()}, beta, load, gain, fo, vn)
    with np.errstate(invalid="ignore", divide="ignore"):
        res = np.log(shape["fc"] / fu)
    out = {"beta": np.full(len(g), np.nan), "ID": np.full(len(g), np.nan)}
    for j in range(len(g)):
        r = res[:, j]
        crossings = np.nonzero(np.isfinite(r[:-1]) & np.isfinite(r[1:]) & (r[:-1] * r[1:] < 0))[0]
        if len(crossings):
            i = crossings[-1]
            t = r[i] / (r[i] - r[i + 1])
            out["beta"][j] = beta[i, 0] + t * (beta[i + 1, 0] - beta[i, 0])
            out["ID"][j] = shape["id_noise"][i, j] + t * (shape["id_noise"][i + 1, j] - shape["id_noise"][i, j])
    return out


def transistor_design(mos, L, gm_id, beta, ID, vs=None, vocm=None, load_spec=None, tail_spec=None, gain=G, fo=FO, vn=VN, ed=ED):
    """The basic OTA sized for the pair's current ID at inversion level gm_id and feedback factor beta, with its tail node at `vs` and its output
    common mode at `vocm` (n-channel pairs; without them the book's bias of `condition`, which is also what p-channel pairs get): the pair and its
    capacitors (a design dict with the keys of `design`, plus the bias `vs`, `vocm`, the pair's thermal noise `sth` and the refined model `refined`)
    and, if `load_spec` and `tail_spec` ((mos, L, gm/ID) of the p-channel load and the tail) are given, the tail and loads as transistors (`real`
    of `circuit`, without gate biases: tail_mos, tail, load_mos, load). Returns (d, real)."""
    if vs is None:
        at = condition(mos)
        vds, vsb = at["VDS"], at["VSB"]
    else:
        vds, vsb = vocm - vs, vs
    p = per_current_at(mos, L, float(gm_id), float(vds), float(vsb))
    W = ID * p["W"]
    cgd, cgg, cdd, cgs = ID * p["cgd"], ID * p["cgg"], ID * p["cdd"], ID * p["cgs"]
    cft = beta * (cgg - cgd) / (1 - (1 + gain) * beta)
    cs = gain * cft
    cl = fo * cs
    gm = gm_id * ID
    gds = gm / p["gm_gds"]
    sth = p["sth"] * ID
    d = {"VDSAT": p["vdsat"], "VT": float(mos.lookup("VT", GM_ID=gm_id, L=L, VDS=vds, VSB=vsb)), "L": L, "gm_id": float(gm_id), "beta": float(beta),
         "beta_rel": float(beta) * (1 + gain), "beta_max": 1 / (1 + gain), "gamma": p["gamma"], "gm": gm, "ID": ID, "JD": p["JD"], "W": W,
         "ng": mos.fingers(W), "CFtot": cft, "CS": cs, "CL": cl, "Cgd": cgd, "CF": cft - cgd, "Cgs": cgs, "Cgg": cgg, "Cdb": cdd - cgd, "Cdd": cdd,
         "VGS": p["vgs"], "gm_gds": p["gm_gds"], "fTi": gm / cgs / (2 * np.pi), "g": gain, "fo": fo, "vn": vn, "ed": ed, "sth": sth}
    if vs is not None:
        d.update({"vs": vs, "vocm": vocm})
    real = load_t = None
    if load_spec is not None:
        lmos, lL, lg = load_spec
        tmos, tL, tg = tail_spec
        one = {"gm": gm, "gds": gds, "sth": sth}
        load = role_at(lmos, "load", ID, VDD - vocm, lL, lg, one)
        tail = role_at(tmos, "tail", 2 * ID, vs, tL, tg, one)
        real = {"tail_mos": tmos, "tail": tail, "load_mos": lmos, "load": load}
        load_t = {"gds": load["gds"], "cdd": load["Cdd"], "sth_ratio": load["sth"] / sth}
    model = refined_from_elements(gm, gds, cgg, cgd, cdd, cs, d["CF"], cl, p["gamma"], mos.TEMP, load_t)
    d.update({"CLtot": model["CLtot"], "L0": model["L0"], "eps_s": -1 / model["L0"], "eps_s_exact": -1 / (1 + model["L0"]), "tau": model["tau"],
              "ts": refined_settling_time(model, ed), "A0": model["A0"], "load_terms": load_t, "refined": model})
    return d, real


def design_for_bandwidth(mos, L, vs, vocm, fu, load_spec=None, tail_spec=None, gain=G, fo=FO, vn=VN, ed=ED, gm_id=np.arange(3.0, 29.01, 0.05)):
    """The least-current design of the basic OTA for the closed-loop -3 dB frequency `fu` and the output noise `vn` by the refined model
    (Example 6.2's design with the pair's drain junction, gate-bulk capacitance and output conductance, and the loads' conductance,
    capacitance and noise, kept): along gm/ID, the feedback factor that gives fu and the current that gives the noise; the minimum of that
    current. Returns (d, real, curve) with the curve {"gm_id", "beta", "ID"} for plotting."""
    at = condition(mos) if vs is None else {"VDS": vocm - vs, "VSB": vs}
    pair = per_current(mos, L, gm_id, at["VDS"], at["VSB"])
    load = load_per_current(load_spec, vocm) if load_spec is not None else None
    sol = solve_bandwidth(pair, load, fu, gain, fo, vn)
    i = int(np.nanargmin(sol["ID"]))
    d, real = transistor_design(mos, L, gm_id[i], sol["beta"][i], sol["ID"][i], vs, vocm, load_spec, tail_spec, gain, fo, vn, ed)
    d["fu"] = fu
    return d, real, {"gm_id": gm_id, "beta": sol["beta"], "ID": sol["ID"]}


def settling_of_shape(mos, L, gm_id, beta, vs, vocm, load_spec, tail_spec, swing, unit=1e-3, **kw):
    """The table-driven settling time of the design of inversion level gm_id and feedback factor beta (at the current `unit`: the response
    does not depend on the scale) for the output step `swing`. Returns (ts, d, real, result)."""
    d, real = transistor_design(mos, L, gm_id, beta, unit, vs, vocm, load_spec, tail_spec, **kw)
    res = ode_settling(mos, d, real, swing, d["A0"], kw.get("ed", ED))
    return res["ts"], d, real, res


def solve_settling(mos, L, gm_id, vs, vocm, load_spec, tail_spec, swing, ts, rels=(0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25), **kw):
    """The feedback factor at which the table-driven settling time of the step `swing` equals `ts` at inversion level gm_id: the largest
    beta that is fast enough (the settling time is not monotonic in beta: a small beta leaves only the parasitic capacitances to charge, a
    large one makes the loop capacitors big and slow; the least current is at the large side). None if no beta settles in `ts`."""
    from scipy.optimize import brentq
    bmax = 1 / (1 + kw.get("gain", G))

    def miss(rel):
        t = settling_of_shape(mos, L, gm_id, rel * bmax, vs, vocm, load_spec, tail_spec, swing, **kw)[0]
        return float(np.log(t / ts)) if np.isfinite(t) else float(np.log(10.0))

    previous = None
    for rel in rels:
        value = miss(rel)
        if value <= 0:
            if previous is None:
                return rel * bmax        # fast enough even at the largest beta tried
            return float(brentq(lambda r: miss(r), rel, previous[0], xtol=2e-3)) * bmax
        previous = (rel, value)
    return None


SATURATION_MARGIN = 0.02    # V, what every device of the circuit with transistors keeps above its VDSAT at the extremes of the output swing


def design_for_settling(mos, L, vs, vocm, load_spec, tail_spec, swing, ts, gm_ids=(16.0, 18.0, 20.0), gain=G, fo=FO, vn=VN, ed=ED):
    """The least-current design of the basic OTA for the settling time `ts` of a differential output step `swing` and the output noise `vn`
    by the table-driven transient (Example 6.3's design with what the book leaves out kept: the loads' and tail's conductance, capacitance
    and noise, the capacitances of the pair, and the lowered drain-source voltages at the extremes of the swing): at each inversion level the
    feedback factor that settles in `ts` and the current that meets the noise there; the minimum along gm/ID (the scan widens while its minimum is
    at an edge, then a parabola through the lowest three points refines it). Returns (d, real, rows): rows has one dict per inversion level
    {"gm_id", "beta", "ID"} (None where no feedback factor settles in `ts`); (None, None, rows) if no inversion level works."""
    kw = {"gain": gain, "fo": fo, "vn": vn, "ed": ed}
    load = load_per_current(load_spec, vocm) if load_spec is not None else None
    rows = {}

    def evaluate(g):
        g = round(float(g), 3)
        if g not in rows:
            beta = solve_settling(mos, L, g, vs, vocm, load_spec, tail_spec, swing, ts, **kw)
            if beta is None:
                rows[g] = {"gm_id": g, "beta": None, "ID": None}
            else:
                shape = loop_shape(per_current(mos, L, g, vocm - vs, vs), beta, load, gain, fo, vn)
                rows[g] = {"gm_id": g, "beta": beta, "ID": float(shape["id_noise"][0])}
        return rows[g]

    def best():
        ok = [r for r in rows.values() if r["ID"] is not None]
        return min(ok, key=lambda r: r["ID"]) if ok else None

    for g in gm_ids:
        evaluate(g)
    step = float(gm_ids[1] - gm_ids[0]) if len(gm_ids) > 1 else 2.0
    for _ in range(4):
        b = best()
        gs = sorted(rows)
        if b is None or gs[0] < b["gm_id"] < gs[-1]:
            break
        evaluate(gs[0] - step if b["gm_id"] == gs[0] else gs[-1] + step)
    b = best()
    if b is None:
        return None, None, [rows[g] for g in sorted(rows)]
    gs = sorted(rows)
    i = gs.index(b["gm_id"])
    if 0 < i < len(gs) - 1 and all(rows[g]["ID"] is not None for g in gs[i - 1:i + 2]):
        x = np.array(gs[i - 1:i + 2])
        y = np.array([rows[g]["ID"] for g in gs[i - 1:i + 2]])
        a2, a1, _ = np.polyfit(x, y, 2)
        if a2 > 0 and x[0] < -a1 / (2 * a2) < x[2]:
            evaluate(-a1 / (2 * a2))
            b = best()
    d, real = transistor_design(mos, L, b["gm_id"], b["beta"], b["ID"], vs, vocm, load_spec, tail_spec, **kw)
    return d, real, [rows[g] for g in sorted(rows)]


def headroom_margins(mos, real, d, vop, vom, vga, vgb, vs):
    """How far the three roles stay from the edge of saturation over a transient (arrays of the node voltages, V): for the loads, the smaller
    of VSD of the two outputs minus the VDSAT the table gives at the load's gate bias and that VSD; for the pair, the same with VDS and VGS of each
    input device; for the tail, its VDS (the tail node) minus its VDSAT. Returns the three margin arrays and their smallest values."""
    load, lmos, tail, tmos = real["load"], real["load_mos"], real["tail"], real["tail_mos"]
    vsd = VDD - np.maximum(vop, vom)
    m_load = vsd - lmos.lookup("VDSAT", VGS=load["VGS"], VDS=vsd, L=load["L"], VSB=0.0)
    vsb = np.clip(vs, 0.0, 0.4)
    m_pair = np.minimum(vop - vs - mos.lookup("VDSAT", VGS=vga - vs, VDS=vop - vs, L=d["L"], VSB=vsb),
                        vom - vs - mos.lookup("VDSAT", VGS=vgb - vs, VDS=vom - vs, L=d["L"], VSB=vsb))
    m_tail = vs - tmos.lookup("VDSAT", VGS=tail["VGS"], VDS=vs, L=tail["L"], VSB=0.0)
    return {"load": m_load, "pair": m_pair, "tail": m_tail, "min_load": float(np.min(m_load)), "min_pair": float(np.min(m_pair)),
            "min_tail": float(np.min(m_tail))}


def tail_inversion(mos, L, vs, margin=SATURATION_MARGIN):
    """The strongest inversion (smallest device) at which the tail keeps `margin` above its VDSAT with its drain at `vs`."""
    return lowest_inversion(mos, L, vs, vs - margin)


def load_length_study(lmos, lengths, vsd, vsd_min, design_fn, margin=SATURATION_MARGIN):
    """The load device at each length of `lengths`: the strongest inversion its headroom allows (VDSAT at most vsd_min - margin, read at the lowest
    VSD it sees; designed at vsd) and the design `design_fn((lmos, L, gm_id))` -> (d, real) that results. Returns one dict per length: L, gm_id, d, real
    (None where no load or no design exists)."""
    out = []
    for L in lengths:
        g = lowest_inversion(lmos, L, vsd, vsd_min - margin, vdsat_at=vsd_min)
        d, real = design_fn((lmos, L, g)) if g is not None else (None, None)
        out.append({"L": L, "gm_id": g, "d": d, "real": real})
    return out


def pick_load(rows, fraction=LOAD_GDS_FRACTION):
    """The row of `load_length_study` with the shortest load whose conductance is at most `fraction` of the pair's (the least current that keeps
    the loop gain: shorter loads need less current but take more of the output conductance)."""
    ok = [r for r in rows if r["d"] is not None and r["real"]["load"]["gds_ratio"] <= fraction]
    return ok[0] if ok else None


def role_row(r, role, d, ref=None):
    """A row of a role candidate table (the columns of the tail and load tables) for the role design r of the circuit with transistors; `ref` is the
    design the verdict compares area and capacitance with."""
    row = {"L (µm)": r["L"] * 1e6, "gm/ID (S/A)": r["gm_id"], "W (µm)": r["W"] * 1e6, "VDSAT (V)": r["VDSAT"], "gate bias (V)": (VDD - r["VGS"]) if role == "load" else r["VGS"],
           "area W·L (µm²)": r["area"] * 1e12}
    if role == "load":
        row.update({"gds / gds of the pair": r["gds_ratio"], "noise power / the pair's": r["noise_ratio"]})
    else:
        row["2 gm1/gds (common mode)"] = r["cm_ratio"]
    row["Cdd (fF)"] = r["Cdd"] * 1e15
    return row


def other_devices(real, d, hv_vds=1.65):
    """The tail and load roles realized with the variants of the PDK, for the candidate tables: {role: {device name: role design or None}}. The RF
    variant of the chosen device (same L and gm/ID: only its layout model differs) and, for information, the 3.3 V device at the inversion level of
    the choice and its own 1.65 V drain-source voltage (it needs a 3.3 V supply)."""
    one = {"gm": d["gm"], "gds": d["gm"] / d["gm_gds"], "sth": d["sth"]}
    out = {}
    for role, key, mos_key in (("load", "load", "load_mos"), ("tail", "tail", "tail_mos")):
        r = real[key]
        family = ROLE_DEVICES[role]
        designs = {}
        for name in family:
            mos = tech.device(name)
            if name == real[mos_key].name:
                designs[name] = r
            elif "_hv_" in name:
                designs[name] = role_at(mos, role, r["ID"], hv_vds, mos.lmin, r["gm_id"], one)
            else:
                designs[name] = role_at(mos, role, r["ID"], r["VDS"], r["L"], r["gm_id"], one)
        out[role] = designs
    return out
