"""The basic OTA of Section 6.1 (Figure 6.2), shared by examples 6.1 to 6.3.

What is here: the book's design equations (6.5) to (6.37) on the lookup tables, the sweeps of
Examples 6.1 and 6.3, a model of the circuit that keeps what the book neglects (the drain
junction, the gate-bulk capacitance, the output conductance), the netlist of Figure 6.8 and
the analysis of its simulations.

Conventions of all three examples
- The input pair is biased as the book's Figure 6.8 does: the output common mode lies VDS = VDD/2
  above the source (the lookups' default), the source sits VTAIL above its rail (the
  tail current source), a p-channel pair mirrors that with its well at its source.
- Every capacitance, current and conductance is per half circuit (one device); the pair's
  differential quantities follow the book: noise counts both devices, SR = 2 ID / CLtot.
"""

from __future__ import annotations

import numpy as np

from bookkit import spice, tech

kB = tech.kB

VDD = 1.2          # V, supply of the LV devices (the book's Figure 6.8)
VDS = VDD / 2      # V, the lookups' default and the book's choice for every lookup of the chapter
VTAIL = 0.2        # V, what the ideal tail current source is given above (below) its rail
R_BIAS = 50e6      # ohm, the gate bias resistors of Figure 6.8 (they set DC only)
CMFB_GAIN = 1000.0  # gain of the ideal common-mode feedback when the loads are transistors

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


def condition(mos):
    """Bias of every lookup of the input pair: VDS = VDD/2; the n-channel pair's bulk is the grounded
    substrate, so its source sits VTAIL above the bulk; the p-channel pair's well is at its source."""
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


def role_design(mos, role, d):
    """The device that realizes an ideal current source of Figure 6.8 for the n-channel pair design d.
    role "tail": 2 ID with VDS = VTAIL; role "load": ID with VDS = VDD minus the output common mode.
    The inversion level is the lowest the headroom allows (VDSAT <= VDS - HEADROOM_MARGIN: the smallest device, and
    for the load the lowest gm, hence the least noise and conductance added to the output). Length: the shortest of the
    device that keeps a load's gds below LOAD_GDS_FRACTION of the pair's (the tail: the shortest). None if the device
    has no such design."""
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


def report_roles(rep, d, example):
    """The device choice for the tail and the loads of the n-channel pair design d (Figure 6.2: the book draws them as
    ideal current sources): one candidate table per role, in the report. Returns {role: (device name, design)} of the choices."""
    from bookkit import eng
    chosen = {}
    for role in ("load", "tail"):
        rows = {}
        designs = {name: role_design(tech.device(name), role, d) for name in ROLE_DEVICES[role]}
        pick = ROLE_DEVICES[role][0]
        ref = designs[pick]
        for name, r in designs.items():
            mos = tech.device(name)
            if r is None:
                rows[name] = {"L (µm)": float("nan"), "verdict": "no design: the headroom or the load's conductance cannot be met"}
                continue
            gate = (VDD - r["VGS"]) if role == "load" else r["VGS"]
            row = {"L (µm)": r["L"] * 1e6, "gm/ID (S/A)": r["gm_id"], "W (µm)": r["W"] * 1e6, "VDSAT (V)": r["VDSAT"], "gate bias (V)": gate,
                   "area W·L (µm²)": r["area"] * 1e12}
            if role == "load":
                row.update({"gds / gds of the pair": r["gds_ratio"], "noise power / the pair's": r["noise_ratio"]})
            else:
                row.update({"2 gm1/gds (common mode)": r["cm_ratio"]})
            row["Cdd (fF)"] = r["Cdd"] * 1e15
            if name == pick:
                row["verdict"] = "smallest device that keeps its headroom" + (" and its conductance" if role == "load" else "")
            elif "_hv_" in name:
                row["verdict"] = (f"needs a 3.3 V supply (thick oxide): area × {r['area'] / ref['area']:.1f}, Cdd × {r['Cdd'] / ref['Cdd']:.1f}"
                                  + (f", noise × {r['noise_ratio'] / ref['noise_ratio']:.2f}" if role == "load" else ""))
            else:
                row["verdict"] = "same design; the RF layout gains nothing at 1 GHz"
            rows[name] = row
        vds = designs[pick]["VDS"]
        what = (f"Load: ID = {eng(d['ID'], 'A')} at VSD = {vds:.2f} V (output common mode {VTAIL + VDS:.1f} V). The inversion level is the lowest that leaves "
                f"{HEADROOM_MARGIN * 1e3:.0f} mV above VDSAT, and L the shortest that keeps the load's gds below {100 * LOAD_GDS_FRACTION:.0f} % of the pair's."
                if role == "load" else
                f"Tail: 2 ID = {eng(2 * d['ID'], 'A')} at VDS = {vds:.2f} V (the book's source node). The inversion level is the lowest that leaves "
                f"{HEADROOM_MARGIN * 1e3:.0f} mV above VDSAT, at the shortest L.")
        rep.candidates(rows, pick, caption=f"{what} Area is the gate area of the realized device." + (
            " Noise power is that of the load's drain current relative to one input device." if role == "load" else ""))
        chosen[role] = (pick, designs[pick])
    return chosen


# ---- the circuit as it is: what the book neglects --------------------------------------------------

def refined_model(mos, L, d, cgg_minus_cgd=None):
    """The small-signal circuit of Figure 6.3 completed with the drain junction capacitance, the
    gate-bulk capacitance and the output conductance, all from the tables at the design's bias. It
    solves exactly to one pole and one right-half-plane zero:
        vod/vsd = -(CS/Ctot) (gm - s CFt) / (gds + beta gm + s CLtot)
    with CFt = CF + Cgd, Ctot = CS + CFt + Cgs + Cgb, beta = CFt / Ctot, CLtot = CL + Cdb + (1 - beta) CFt.
    Returns its quantities (SI)."""
    at = condition(mos)
    W, gm_id = d["W"], d["gm_id"]
    cgg = W * float(mos.lookup("CGG_W", GM_ID=gm_id, L=L, **at))
    cgd = W * float(mos.lookup("CGD_W", GM_ID=gm_id, L=L, **at))
    cdd = W * float(mos.lookup("CDD_W", GM_ID=gm_id, L=L, **at))
    gds = d["gm"] / float(mos.lookup("GM_GDS", GM_ID=gm_id, L=L, **at))
    return refined_from_elements(d["gm"], gds, cgg, cgd, cdd, d["CS"], d["CF"], d["CL"], d["gamma"], mos.TEMP)


def refined_from_elements(gm, gds, cgg, cgd, cdd, cs, cf, cl, gamma, temperature):
    """`refined_model` for given element values (the PSP operating point of a simulation, or the tables)."""
    cg0 = cgg - cgd                     # gate capacitance to the source and the bulk
    cft = cf + cgd
    ctot = cs + cft + cg0
    beta = cft / ctot
    co0 = cl + (cdd - cgd)              # the output node's own capacitance: load and drain junction
    cltot = co0 + (1 - beta) * cft
    gt = gds + beta * gm
    l0 = beta * gm / gds
    a0 = cs / cft * l0 / (1 + l0)
    wp = gt / cltot
    wz = gm / cft
    v2 = 2 * gamma * kB * temperature / (beta * cltot) * l0 / (1 + l0)
    tau = 1 / wp
    ts_factor = 1 + 1 / (wz * tau)
    return {"beta": beta, "CFt": cft, "Ctot": ctot, "CLtot": cltot, "L0": l0, "A0": a0, "gain_error": -1 / (1 + l0), "gm": gm, "gt": gt,
            "fu_loop_exact": wp / (2 * np.pi) * float(np.sqrt((l0 - 1) / (l0 + 1))),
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
    """Source (tail node), gate bias and output common mode of the pair, V."""
    if is_n(mos):
        s = VTAIL
        return {"s": s, "vb": s + d["VGS"], "vocm": s + VDS}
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
        lines += [tail_mos.instance("MT", "s", "vgt", "0", "0", W=tail["W"], L=tail["L"]), f"VGT vgt 0 {real['vgt']:.6g}",
                  load_mos.instance("MLA", "op", "vgl", "vdd", "vdd", W=load["W"], L=load["L"]),
                  load_mos.instance("MLB", "om", "vgl", "vdd", "vdd", W=load["W"], L=load["L"]),
                  # ideal common-mode feedback: the load gates follow the common mode of the outputs with a gain of CMFB_GAIN,
                  # through a 1 us low-pass filter: faster, the gain times the load's Cgd/Ctot would make the loop unstable
                  f"BCMFB vgm 0 V = {real['vgl']:.6g} + {CMFB_GAIN:g}*({cm} - V(vocm))",
                  "RCMFB vgm vgl 1k noisy=0", "CCMFB vgl 0 1n",
                  f".nodeset v(op)={v['vocm']:.4g} v(om)={v['vocm']:.4g} v(s)={v['s']:.4g} v(vgl)={real['vgl']:.4g} v(vgm)={real['vgl']:.4g}"]
    elif n:
        lines += [f"ITAIL s 0 DC {2 * d['ID']:.9g}",
                  f"BLA vdd op I = {d['ID']:.9g} + 1*(V(vocm) - {cm})",
                  f"BLB vdd om I = {d['ID']:.9g} + 1*(V(vocm) - {cm})"]
    else:
        lines += [f"ITAIL vdd s DC {2 * d['ID']:.9g}",
                  f"BLA op 0 I = {d['ID']:.9g} + 1*({cm} - V(vocm))",
                  f"BLB om 0 I = {d['ID']:.9g} + 1*({cm} - V(vocm))"]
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
    extra = [] if real is None else [*spice.operating_point("MT", real["tail_mos"]), *spice.operating_point("MLA", real["load_mos"])]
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


def simulate_step(name, mos, d, vstep, stop=4e-9, step=2e-12, sense=False, reltol=1e-5, real=None):
    """Transient response of Figure 6.8 to a differential input step of `vstep` volts at 1 ns. With
    `sense` the currents of M1A and M1B are written too: those through the drain terminals (i(vma), i(vmb); they include
    the displacement currents of Cgd and Cdb) and the channel currents of the model (`channel_currents`)."""
    vectors = "v(op) v(om) v(ip) v(im) v(s)"
    if sense:
        vectors += f" i(vma) i(vmb) @{mos.probe('M1A')}[ids] @{mos.probe('M1B')}[ids]"
    deck = [f"* {name}: step response of the basic OTA", *tech.header(*_devices(mos, real)), *circuit(mos, d, vstep=vstep, sense=sense, real=real),
            f".options reltol={reltol:g} abstol=1e-13 vntol=1e-9",
            ".control", "op", "print v(s) v(op) v(om)", f"save {vectors}",
            f"tran {step:g} {stop:g} 0 {step:g}",
            f"write {name}_tran.raw {vectors}",
            ".endc", ".end"]
    return spice.run(name, deck)


def real_bias(name, mos, d, tail_mos, tail, load_mos, load, iterations=8):
    """DC solution of Figure 6.8 with the tail and the loads as transistors: the tail gate voltage that gives the
    tail 2 ID and the gate bias of the pair that puts the tail node at VTAIL (Newton iteration on two operating
    points; the load gates follow the ideal common-mode feedback). Returns the `real` dict that `circuit` takes."""
    v0 = bias_voltages(mos, d)
    real = {"tail_mos": tail_mos, "tail": tail, "load_mos": load_mos, "load": load, "vgt": tail["VGS"], "vb": v0["vb"],
            "vgl": VDD - load["VGS"]}

    def residual(vgt, vb):
        trial = dict(real, vgt=vgt, vb=vb)
        deck = [f"* {name}: DC bias", *tech.header(mos, tail_mos, load_mos), *circuit(mos, d, real=trial), ".control", "op",
                "print v(s) v(op) v(om) v(vgl)", *spice.operating_point("MT", tail_mos, ["id"]), *spice.operating_point("MLA", load_mos, ["id"]), ".endc", ".end"]
        r = spice.run(name, deck)
        return np.array([(r["mt_id"] - 2 * d["ID"]) / d["ID"], (r["v(s)"] - v0["s"]) / 0.01]), r

    x = np.array([real["vgt"], real["vb"]])
    for _ in range(iterations):
        f0, r = residual(*x)
        real["vgl"] = r["v(vgl)"]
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
