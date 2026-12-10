"""The charge amplifier of Section 5.5, shared by Examples 5.6 to 5.11.

Book equations (page images 282 to 297): CFtot = CF + Cgd and C1 = Cdd + CB (5.21),
wc = CFtot / (CF + CS + Cgg) * gm / C1 (5.23), in^2 = 4 k T gamma / gm * w^2 (CS + CF + Cgg)^2 (5.24),
in^2 = 4 k T gamma w^2 / wc * (CS + CF + Cgg) * CFtot / C1 (5.25), Cgg = (CS + CF) / (CFtot wT / (C1 wc) - 1)
(5.32) and the current factor K = (ID/gm) / (1 - C1 wc / (CFtot wT))^2 (5.34).

This module holds what the scripts of Examples 5.6 to 5.11 share: the sizing of Examples 5.7 and 5.8 with
lookups, the corner-aware design of Section 5.6.3, the simulation circuit of Figure 5.33 and its
measurements, and the small-signal model of the circuit that shows what the book's formulas leave out.

The kit's tables hold the RF variants at ss 125 C and ff -40 C that the corner study of Example 5.11 needs.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.interpolate import PchipInterpolator

from bookkit import spice, tech

# The book's specification (Examples 5.7 and 5.8)
FC = 3e9             # bandwidth wc / 2 pi (Hz)
NOISE = 50e-12       # input noise current density at fc (A/rtHz)
CS = 1e-12           # transducer capacitance (F)
FO = 3.0             # CFtot / C1, "approximate buffer fan-out"
FO_BUFFER_MAX = 5.0  # page 284: a wideband buffer's fan-out CF/CB is "typically limited to 2...5"
GM_ID = np.arange(5.0, 25.0 + 1e-9, 0.1)  # the book's sweep, gm_ID = 5:0.1:25
R_BIAS = 1e6         # the resistor across CF of Figure 5.33

# The devices that Examples 5.7 to 5.9 and 5.11 compare: both polarities of the LV, RF and HV transistors at their
# shortest channel, and the LV n-channel device at 0.2 um as well. The RF variants are the models of the PDK's RF layout.
CANDIDATES = [
    ("sg13_lv_nmos", 0.13e-6), ("sg13_lv_nmos", 0.2e-6), ("sg13_lv_pmos", 0.13e-6),
    ("sg13_lv_rf_nmos", 0.13e-6), ("sg13_lv_rf_pmos", 0.13e-6), ("sg13_hv_nmos", 0.45e-6), ("sg13_hv_pmos", 0.4e-6),
]

# The three conditions of Example 5.11 and Table 5.14: slow/hot, nominal, fast/cold as (corner, temperature in C)
NOMINAL = ("tt", 27)
CONDITIONS = {"slow/hot": ("ss", 125), "nominal": NOMINAL, "fast/cold": ("ff", -40)}


def kt4(mos):
    """4 k T of a device's table (J)."""
    return 4 * tech.kB * mos.TEMP


def label(name, L):
    """The row name of a candidate device at a gate length."""
    return f"{name}, L = {L * 1e6:g} µm"


def gamma_at(mos, L, gm_id):
    """gamma = STH / (4 k T gm) at an inversion level (the book assumes a constant 0.7)."""
    return mos.lookup("STH_GM", GM_ID=gm_id, L=L) / kt4(mos)


def k_factor(wt, gm_id, fc=FC, fo=FO):
    """(5.34): (ID/gm) / (1 - C1 wc / (CFtot wT))^2, NaN where wT is too low for the bandwidth."""
    x = 2 * np.pi * fc / (fo * np.asarray(wt, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x < 1, 1 / ((1 - x) ** 2 * np.asarray(gm_id, dtype=float)), np.nan)


def optimum(mos, L, *, fc=FC, fo=FO, weigh_gamma=False, gm_id=GM_ID):
    """gm/ID that minimizes K (5.34) on the book's sweep (`weigh_gamma`: K times the table's gamma
    instead of the book's constant gamma). Returns (gm/ID, fT, K on the sweep, wT on the sweep)."""
    wt = mos.lookup("GM_CGG", GM_ID=gm_id, L=L)
    k = k_factor(wt, gm_id, fc, fo)
    if weigh_gamma:
        k = k * gamma_at(mos, L, gm_id)
    if not np.any(np.isfinite(k)):
        return np.nan, np.nan, k, wt
    i = int(np.nanargmin(k))
    return float(gm_id[i]), float(wt[i] / (2 * np.pi)), k, wt


def size(mos, L, gm_id, *, fc=FC, noise=NOISE, cs=CS, fo=FO, gamma=None):
    """Example 5.8 as the book does it, with lookups at VDS = half the supply: (5.32)
    gives Cgg/(CS + CF), (5.25) CS + CF, then gm = wT Cgg, ID = gm / (gm/ID), W = ID / JD, and the
    buffer's capacitance CB = C1 - Cdd with C1 = CFtot / fo from (5.21). (The book subtracts Cgd
    only, which leaves the drain's junction capacitance out of C1.) `gamma`: the book's 0.7, or None
    for the table's value at the operating point. Works on arrays of gm/ID; a number gives floats."""
    gm_id = np.asarray(gm_id, dtype=float)
    wc = 2 * np.pi * fc
    wt = mos.lookup("GM_CGG", GM_ID=gm_id, L=L)
    gam = gamma_at(mos, L, gm_id) if gamma is None else gamma
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(fo * wt / wc > 1, 1 / (fo * wt / wc - 1), np.nan)  # Cgg/(CS + CF), (5.32)
        csf = noise ** 2 / (kt4(mos) * gam * wc) / ((1 + r) * fo)        # CS + CF, (5.25)
        cgg = r * csf
        gm = wt * cgg
        ID = gm / gm_id
        jd = mos.lookup("ID_W", GM_ID=gm_id, L=L)
        W = ID / jd
        cgd = W * mos.lookup("CGD_W", GM_ID=gm_id, L=L)
        cdd = W * mos.lookup("CDD_W", GM_ID=gm_id, L=L)
        cf = csf - cs
        c1 = (cf + cgd) / fo
        cb = c1 - cdd
        buffer_fo = np.where(cb > 0, cf / cb, np.nan)
    d = dict(gm_id=gm_id, L=L, fT=wt / (2 * np.pi), gamma=gam, ratio=r, cs_cf=csf, cgg=cgg, gm=gm, ID=ID,
             JD=jd, W=W, cgd=cgd, cdd=cdd, cf=cf, c1=c1, cb=cb, buffer_fo=buffer_fo, area=W * L,
             vgs=mos.lookup_vgs(GM_ID=gm_id, L=L), fc=fc, noise=noise, cs=cs, fo=fo)
    if gm_id.ndim == 0:
        d = {key: (float(value) if np.ndim(value) == 0 and not isinstance(value, str) else value) for key, value in d.items()}
    return d


def feasible(d, fo_max=FO_BUFFER_MAX):
    """Where the amplifier can be built: the device reaches the bandwidth (Cgg finite), CF > 0 and the
    buffer's capacitance CB > 0 with the fan-out CF/CB that the book allows."""
    with np.errstate(invalid="ignore"):
        return np.isfinite(d["ID"]) & (d["cf"] > 0) & (d["cb"] > 0) & (d["buffer_fo"] <= fo_max)


def problems(d, fo_max=FO_BUFFER_MAX):
    """What keeps a sized amplifier (one inversion level) from being built, as short texts."""
    out = []
    if not np.isfinite(d["ID"]):
        return [f"fT = {d['fT'] / 1e9:.1f} GHz is below fc/{d['fo']:g}"]
    if d["cf"] <= 0:
        out.append("CF < 0")
    if d["cb"] <= 0:
        out.append("CB < 0")
    elif d["buffer_fo"] > fo_max:
        out.append(f"buffer FO = CF/CB = {d['buffer_fo']:.1f} > {fo_max:g}")
    return out


def candidate(name, L, *, corner="tt", temperature=27, fc=FC, noise=NOISE, cs=CS, fo=FO, gm_id=None, gamma=None):
    """One device at one length: its K optimum (or the given gm/ID), the amplifier sized there, the
    book's current factor ID/(4 k T w_c^2 (CS+CF)^2 / in^2) = gamma K at it (what the drain current
    is for a given CS + CF), and what keeps it from being built. The 3.3 V devices are looked up at
    half their own supply (VDS = 1.65 V) and flagged as needing that supply, which the 1.2 V circuit
    of the book does not have."""
    mos = tech.device(name, corner, temperature)
    out = dict(name=name, mos=mos, L=L, flags=[], design=None, figure=np.nan, g=np.nan)
    supply = [f"needs a {mos.vdd:g} V supply"] if mos.family == "hv" else []
    if gm_id is None:
        g, _, _, _ = optimum(mos, L, fc=fc, fo=fo)
        if not np.isfinite(g):
            wt = mos.lookup("GM_CGG", GM_ID=GM_ID, L=L)
            out["flags"] = supply + [f"fT at most {np.nanmax(wt) / (2 * np.pi) / 1e9:.1f} GHz, below fc/{fo:g} at every inversion level"]
            return out
    else:
        g = float(gm_id)
    d = size(mos, L, g, fc=fc, noise=noise, cs=cs, fo=fo, gamma=gamma)
    out.update(g=g, design=d, flags=supply + problems(d))
    if np.isfinite(d["ID"]):
        out["figure"] = float(d["gamma"] * k_factor(d["fT"] * 2 * np.pi, g, fc, fo))
    return out


def candidate_refined(name, L, *, corner="tt", temperature=27, fc=FC, noise=NOISE, cs=CS, fo=FO, gm_id=None):
    """One device at one length sized with the two-node model (`size_refined_at`): at the inversion level of the least
    drain current among the buildable ones, or at the given gm/ID. `design` is None where the device cannot reach the
    specification; `flags` lists what keeps the design from being built (the 3.3 V devices need their supply; they are
    sized for the circuit's own bias, VDS = VGS, like every device); `book` is the book's flow (`candidate`) for the
    same device, for the before-and-after comparison; the figure of merit is the drain current."""
    mos = tech.device(name, corner, temperature)
    curves = bias_curves(mos, L)
    out = dict(name=name, mos=mos, L=L, curves=curves, flags=[], design=None, figure=np.nan, g=np.nan,
               book=candidate(name, L, corner=corner, temperature=temperature, fc=fc, noise=noise, cs=cs, fo=fo, gm_id=gm_id))
    supply = [f"needs a {mos.vdd:g} V supply"] if mos.family == "hv" else []
    if gm_id is None:
        d, designs = least_current_design(curves, L, fc=fc, noise=noise, cs=cs, fo=fo)
        if d is None:
            built = [x for x in designs if x is not None]
            d = min(built, key=lambda x: x["ID"]) if built else None
    else:
        d = size_refined_at(bias_model(curves), L, float(gm_id), fc=fc, noise=noise, cs=cs, fo=fo)
    out["flags"] = supply + refined_problems(d)
    if d is not None:
        out.update(design=d, figure=d["ID"], g=d["gm_id"])
    return out


def fc_limit(mos, L, *, at_optimum, noise=NOISE, cs=CS, fo=FO, start=1e9, stop=20e9, step=0.25e9):
    """The highest bandwidth at which an amplifier of this device can be built for the noise target:
    with the K optimum itself buildable (`at_optimum`), or with some inversion level of the sweep.
    NaN if not even `start` can be reached."""

    def built(fc):
        sweep = size(mos, L, GM_ID, fc=fc, noise=noise, cs=cs, fo=fo)
        good = feasible(sweep)
        if not at_optimum:
            return bool(good.any())
        g, _, _, _ = optimum(mos, L, fc=fc, fo=fo)
        return bool(np.isfinite(g) and good[int(np.argmin(np.abs(GM_ID - g)))])

    last = np.nan
    for fc in np.arange(start, stop + step / 2, step):
        if not built(fc):
            break
        last = fc
    if not np.isfinite(last):
        return np.nan
    low, high = last, last + step
    for _ in range(10):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if built(middle) else (low, middle)
    return low


def bias_curves(mos, L):
    """The table along the line VDS = VGS, which is how the simulation circuit biases the device (the
    gate joins the drain for DC): ID, gm, gds, Cgs, Cgd, Cdd, Cgg and the drain noise density per
    metre of width at every VGS of the table. Kept apart from the table so that other corners can be
    evaluated without loading it again."""
    grid = mos.VGS[(mos.VGS > 0.05) & (mos.VGS <= mos.VDS[-1])]
    curves = {"vgs": grid, "kt4": kt4(mos)}
    for key in ("ID", "GM", "GDS", "CGS", "CGD", "CDD", "CGG", "STH"):
        curves[key.lower()] = np.asarray(mos.lookup(f"{key}_W", VGS=grid, VDS=grid, L=L), dtype=float)
    return curves


class BiasModel:
    """The device along the line VDS = VGS (as the simulation circuit biases it) as smooth functions of VGS: ID, gm,
    gds, cgs, cgd, cdd, cgg and the drain noise density per metre of width. ID rises by 15 % per 10 mV step in
    weak inversion, so every quantity is interpolated as its logarithm with a monotone spline."""
    KEYS = ("id", "gm", "gds", "cgs", "cgd", "cdd", "cgg", "sth")

    def __init__(self, curves):
        grid = curves["vgs"]
        good = np.ones(len(grid), dtype=bool)
        for key in self.KEYS:
            good &= np.isfinite(curves[key]) & (curves[key] > 0)
        self.kt4 = curves["kt4"]
        self.vgs = grid[good]
        self.splines = {key: PchipInterpolator(self.vgs, np.log(curves[key][good])) for key in self.KEYS}
        self.fine = np.linspace(self.vgs[0], self.vgs[-1], 4000)
        self.fine_id = np.exp(self.splines["id"](self.fine))
        gm_id = np.exp(self.splines["gm"](self.fine) - self.splines["id"](self.fine))
        top = int(np.argmax(gm_id))  # the strong-inversion side of the gm/ID maximum, as the book's cross-lookup
        self.top_gm_id = float(gm_id[top])
        self.strong_vgs, self.strong_gm_id = self.fine[top:], gm_id[top:]

    def at_vgs(self, vgs):
        """Per metre of width: vgs, and id, gm, gds, cgs, cgd, cdd, cgg, sth, gamma (a dimensionless number)."""
        out = {"vgs": float(vgs)}
        for key in self.KEYS:
            out[key] = float(np.exp(self.splines[key](vgs)))
        out["gamma"] = out["sth"] / (self.kt4 * out["gm"])
        return out

    def at_density(self, jd):
        """The bias with the current density ID/W = jd (A/m)."""
        return self.at_vgs(float(np.interp(np.log(jd), np.log(self.fine_id), self.fine)))

    def at_gm_id(self, g):
        """The bias with gm/ID = g on the strong-inversion side; None where the device cannot reach it."""
        if not (self.strong_gm_id[-1] <= g <= self.strong_gm_id[0]):
            return None
        return self.at_vgs(float(np.interp(-g, -self.strong_gm_id, self.strong_vgs)))


def bias_model(curves):
    """The BiasModel of `bias_curves` output (made once and kept in the dict)."""
    if "_model" not in curves:
        curves["_model"] = BiasModel(curves)
    return curves["_model"]


def bias_point(curves, W, ID):
    """The device of width W at the current ID on `bias_curves`: VGS (= VDS) and the whole device's gm, gds,
    cgs, cgd, cdd, cgg, sth and gamma."""
    w = bias_model(curves).at_density(ID / W)
    out = {"vgs": w["vgs"], "vds": w["vgs"]}
    for key in ("gm", "gds", "cgs", "cgd", "cdd", "cgg", "sth"):
        out[key] = W * w[key]
    out["gamma"] = w["gamma"]
    return out


def operating_point(mos, L, W, ID):
    """`bias_point` of a device's own table."""
    return bias_point(bias_curves(mos, L), W, ID)


def corner_curves(name, L, conditions=CONDITIONS):
    """`bias_curves` of the device `name` at every (corner, temperature) of `conditions`: {key: curves}. The table of a
    condition other than the nominal one is read, used and dropped, so that only one corner table is in memory at a time."""
    curves = {}
    for key in conditions.values():
        mos = tech.device(name) if key == NOMINAL else tech.Mos(name, *key)
        curves[key] = bias_curves(mos, L)
        del mos
        tech._table.cache_clear()
    return curves


# --- sizing with the circuit's exact small-signal model --------------------------------------------------

def model_response(p, cf, cb, *, cs=CS, f_noise=FC):
    """The two-node model of Figure 5.33 (small_signal) for the device values p, CF and CB: the mid-band gain (at 10 MHz),
    the -3 dB bandwidth fc in Hz (NaN if the response never falls by 3 dB between 100 MHz and 100 GHz) and the input
    noise current density at f_noise (A/rtHz)."""
    d = dict(cf=cf, cb=cb, cs=cs)

    def level(f):
        gain, _ = small_signal(np.asarray([f]), p, d)
        return float(np.abs(gain[0]))

    mid = level(1e7)
    target = mid / np.sqrt(2)
    lo, hi = np.log(1e8), np.log(1e11)
    if level(np.exp(lo)) < target or level(np.exp(hi)) > target:
        return mid, np.nan, np.nan
    for _ in range(40):
        middle = 0.5 * (lo + hi)
        lo, hi = (middle, hi) if level(np.exp(middle)) > target else (lo, middle)
    _, noise = small_signal(np.asarray([f_noise]), p, d)
    return mid, float(np.exp(0.5 * (lo + hi))), float(noise[0])


def scaled(w, W):
    """The per-width values `w` of a BiasModel for a device of width W, as the small-signal model's dict."""
    p = {key: W * w[key] for key in ("gm", "gds", "cgs", "cgd", "cdd", "cgg", "sth")}
    p["gamma"] = w["gamma"]
    return p


def size_refined_at(bm, L, g, *, fc=FC, noise=NOISE, cs=CS, fo=FO):
    """The amplifier of Example 5.8 sized with the circuit's two-node model in place of (5.23) to (5.25): at the
    inversion level g the width W and the feedback capacitor CF are found so that the model's -3 dB bandwidth is `fc`
    and its input noise at fc is `noise`; the buffer's capacitance is CB = C1 - Cdd with C1 = (CF + Cgd)/fo, as in
    the book (the fan-out CFtot/C1 is its assumption). The bias is the circuit's own, VDS = VGS. Returns a dict
    like `size` for one inversion level, or None where it is not reachable (the device is too slow, or the
    solution does not exist)."""
    w = bm.at_gm_id(g)
    if w is None:
        return None
    wc = 2 * np.pi * fc
    wt = w["gm"] / w["cgg"]
    if fo * wt / wc <= 1:
        return None
    r = 1 / (fo * wt / wc - 1)                                   # the book's guess: (5.32) and (5.25)
    csf = noise ** 2 / (bm.kt4 * w["gamma"] * wc) / ((1 + r) * fo)
    x0 = np.log([r * csf / w["cgg"], max(csf - cs, 1e-15)])

    def parts(x):
        W, cf = np.exp(x)
        p = scaled(w, W)
        cb = (cf + p["cgd"]) / fo - p["cdd"]
        return W, cf, p, cb

    def residual(x):
        W, cf, p, cb = parts(x)
        _, f_c, n_c = model_response(p, cf, cb, cs=cs, f_noise=fc)
        return [np.log(f_c / fc), np.log(n_c / noise)]

    from scipy.optimize import root
    try:
        with np.errstate(all="ignore"):
            sol = root(residual, x0, method="hybr", options={"xtol": 1e-9})
    except (ValueError, FloatingPointError):
        return None
    if not sol.success or not np.all(np.isfinite(sol.x)) or np.max(np.abs(residual(sol.x))) > 1e-4:
        return None
    W, cf, p, cb = parts(sol.x)
    mid, f_c, n_c = model_response(p, cf, cb, cs=cs, f_noise=fc)
    ID = W * w["id"]
    d = dict(gm_id=float(g), L=L, fT=p["gm"] / p["cgg"] / (2 * np.pi), gamma=w["gamma"], ratio=p["cgg"] / (cs + cf), cs_cf=cs + cf, cgg=p["cgg"],
             gm=p["gm"], gds=p["gds"], cgs=p["cgs"], sth=p["sth"], ID=ID, JD=w["id"], W=W, cgd=p["cgd"], cdd=p["cdd"], cf=cf,
             c1=(cf + p["cgd"]) / fo, cb=cb, buffer_fo=cf / cb if cb > 0 else np.nan, area=W * L, vgs=w["vgs"], vds=w["vgs"],
             fc=fc, noise=noise, cs=cs, fo=fo, model_fc=f_c, model_noise=n_c, model_mid=mid, p=p)
    return d


def size_refined(curves, L, gm_id=GM_ID, **kw):
    """`size_refined_at` over a sweep of inversion levels: a list of designs (None where there is none)."""
    bm = bias_model(curves)
    return [size_refined_at(bm, L, float(g), **kw) for g in gm_id]


def feasible_design(d, fo_max=FO_BUFFER_MAX):
    """A refined design can be built: CF > 0 and the buffer's CB > 0 with a fan-out CF/CB of at most fo_max."""
    return d is not None and d["cf"] > 0 and d["cb"] > 0 and d["buffer_fo"] <= fo_max


def least_current_design(curves, L, **kw):
    """The refined design of the least drain current among the buildable inversion levels of the book's sweep
    (None if there is none), with the list of all of them."""
    designs = size_refined(curves, L, **kw)
    good = [d for d in designs if feasible_design(d)]
    if not good:
        return None, designs
    return min(good, key=lambda d: d["ID"]), designs


def refined_problems(d, fo_max=FO_BUFFER_MAX):
    """What keeps a refined design from being built, as short texts."""
    if d is None:
        return ["no inversion level meets the specification with a buildable buffer (CF > 0, CB > 0, CF/CB at most 5)"]
    out = []
    if d["cf"] <= 0:
        out.append("CF < 0")
    if d["cb"] <= 0:
        out.append("CB < 0")
    elif d["buffer_fo"] > fo_max:
        out.append(f"buffer FO = CF/CB = {d['buffer_fo']:.1f} > {fo_max:g}")
    return out


def corner_predictions(curves_by_corner, d, nominal):
    """What the exact small-signal model gives for the sized amplifier `d` at every corner of `curves_by_corner`
    ({(corner, temperature): bias_curves}) at the design's constant current: the operating point (gm,
    capacitances and gamma from that corner's table), the bandwidth fc and the noise at fc of the two-node model
    (and, for the comparison with the book's closed forms, (5.23) and (5.24)), and the ratio of each to
    the `nominal` corner's."""
    pred = {}
    for key, curves in curves_by_corner.items():
        p = bias_point(curves, d["W"], d["ID"])
        _, f_c, n_c = model_response(p, d["cf"], d["cb"], cs=d["cs"], f_noise=FC)
        pred[key] = dict(p=p, gm=p["gm"], fc=f_c, noise=n_c, book_fc=book_bandwidth(p, d), book_noise=float(book_noise(p, FC, d)))
    ref = pred[nominal]
    for value in pred.values():
        for quantity in ("gm", "fc", "noise"):
            value[quantity + "_ratio"] = value[quantity] / ref[quantity]
    return pred


def predistorted_design(L, curves_by_corner, nominal, *, fc=FC, noise=NOISE, cs=CS, fo=FO, with_noise_margin, passes=5):
    """Section 5.6.3, the book's second flow: size at the nominal corner for pre-distorted targets. The bandwidth
    target rises by the largest bandwidth loss over the corners (the book: gm falls by 30 % at slow/hot, so
    1/0.7 = 1.4); the noise target is the same noise at the raised bandwidth (the book), or, with
    `with_noise_margin`, lowered by the largest noise increase over the corners as well. The sizing is the
    refined one (`least_current_design`) at the nominal tables and the losses are those of the two-node model at
    every corner's tables for the design's constant current, which depend on the design, so the sizing is
    repeated `passes` times. Returns the design, the history of every pass and the predictions of the last."""
    bandwidth_loss, noise_gain, history = 1.0, 1.0, []
    for _ in range(passes):
        fc_nom = fc / bandwidth_loss
        noise_nom = noise * (fc_nom / fc) / noise_gain if with_noise_margin else noise
        d, _ = least_current_design(curves_by_corner[nominal], L, fc=fc_nom, noise=noise_nom, cs=cs, fo=fo)
        if d is None:
            return None, history, None
        pred = corner_predictions(curves_by_corner, d, nominal)
        bandwidth_loss = min(v["fc_ratio"] for v in pred.values())
        noise_gain = max(v["noise_ratio"] for v in pred.values())
        history.append(dict(fc_nom=fc_nom, noise_nom=noise_nom, gm_id=d["gm_id"], ID=d["ID"], bandwidth_loss=bandwidth_loss, noise_gain=noise_gain))
    return d, history, pred


def run_corners(prefix, mos, d, corners, *, cells=1, points=40):
    """Figure 5.33 in ngspice at every (corner, temperature) of `corners`: {key: (Result, measurement)}."""
    runs = {}
    for corner, temperature in corners:
        name = f"{prefix}_{corner}_{tech.temperature_label(temperature)}"
        sim = spice.run(name, deck(mos, name, d, header=corner_header(mos, corner, temperature), cells=cells, points=points))
        runs[(corner, temperature)] = (sim, measure(sim, name))
    return runs


# --- the simulation circuit of Figure 5.33 -----------------------------------------------------------

def corner_header(mos, corner, temperature):
    """The .lib and temperature lines of a corner of `mos`'s family (header() of the kit takes them
    from a device with that corner's table, which a simulation alone does not need)."""
    return [f".lib {mos.library} mos_{corner}", f".options TEMP = {temperature} TNOM = {temperature}"]


def deck(mos, name, d, *, cb=None, header=None, cells=1, f_start=1e6, f_stop=1e11, points=40, noise=True):
    """Figure 5.33: M1 with its ideal current source ID, the buffer (CB and a unity voltage-controlled
    source), CF with the 1 Mohm that biases the gate (the gate sits at the drain's DC voltage, so
    VDS = VGS), and the transducer's CS in series with the test source. M1 is one device of the
    PDK or `cells` parallel ones of W/cells. Writes <name>_ac.raw (v(vo)) and <name>_noise.raw (the
    noise referred to vtest)."""
    cb = d["cb"] if cb is None else cb
    header = tech.header(mos) if header is None else header
    w_cell = d["W"] / cells
    if mos.polarity == "n":
        device = mos.instance("M1", "v1", "g", "0", "0", W=w_cell, L=d["L"], m=cells)
        source = f"ID vdd v1 DC {d['ID']}"
    else:  # the source and bulk at the supply, the current source pulls the drain down
        device = mos.instance("M1", "v1", "g", "vdd", "vdd", W=w_cell, L=d["L"], m=cells)
        source = f"ID v1 0 DC {d['ID']}"
    lines = [
        f"* Charge amplifier of Figure 5.33: {name}",
        *header,
        device,
        source,
        f"VDD vdd 0 {mos.vdd}",
        f"CB v1 0 {cb}",
        "EBUF vo 0 v1 0 1",
        f"CF vo g {d['cf']}",
        f"RBIAS vo g {R_BIAS}",
        f"CS g tin {d['cs']}",
        "VTEST tin 0 DC 0 AC 1",
        ".control",
        "op",
        *spice.operating_point("M1", mos),
        *transcapacitance("M1", mos),
        f"ac dec {points} {f_start} {f_stop}",
        f"write {name}_ac.raw v(vo)",
    ]
    if noise:
        lines += [f"noise v(vo) vtest dec {points} {f_start} {f_stop}", "setplot noise1",
                  f"write {name}_noise.raw inoise_spectrum onoise_spectrum"]
    lines += [".endc", ".end"]
    return lines


def _crossing(f, h, level):
    """Frequency where the falling curve h crosses `level` (log-linear interpolation)."""
    below = np.nonzero(h < level)[0]
    if len(below) == 0 or below[0] == 0:
        return np.nan
    i = below[0]
    t = (level - h[i - 1]) / (h[i] - h[i - 1])
    return float(np.exp(np.log(f[i - 1]) + t * (np.log(f[i]) - np.log(f[i - 1]))))


def measure(sim, name, cs=CS, f_noise=FC, f_mid=1e7):
    """What the book reads off Figure 5.34: the mid-band gain (at 10 MHz, far above the corner of
    the bias resistor with CF and far below fc), the bandwidth where the gain has fallen by 3 dB, and
    the input-referred noise current density, the noise referred to vtest times w CS (the transducer
    is a current source across CS), at f_noise."""
    ac = sim.raw(f"{name}_ac.raw")
    f, h = ac["frequency"].real, np.abs(ac["v(vo)"])
    mid = float(np.exp(np.interp(np.log(f_mid), np.log(f), np.log(h))))
    out = {"f": f, "h": h, "mid": mid, "fc": _crossing(f, h, mid / np.sqrt(2))}
    if os.path.exists(os.path.join(spice.SIM, f"{name}_noise.raw")):
        noise = sim.raw(f"{name}_noise.raw")
        fn = noise["frequency"].real
        i_in = noise["inoise_spectrum"].real * 2 * np.pi * fn * cs
        out.update(fn=fn, i_noise=i_in, noise=float(np.exp(np.interp(np.log(f_noise), np.log(fn), np.log(i_in)))))
    return out


def bias_deck(mos, name, W, L, ID, vds=None, *, cells=1):
    """One transistor biased as the lookups are: an ideal current source ID and a loop that sets the
    gate for the wanted VDS (default half the supply) and is open at AC (as in Example 3.1)."""
    vds = mos.vdd / 2 if vds is None else vds
    if mos.polarity == "n":
        device = mos.instance("M1", "out", "g", "0", "0", W=W / cells, L=L, m=cells)
        source, reference = f"ID vdd out DC {ID}", f"VREF ref 0 {vds}"
    else:
        device = mos.instance("M1", "out", "g", "vdd", "vdd", W=W / cells, L=L, m=cells)
        source, reference = f"ID out 0 DC {ID}", f"VREF ref 0 {mos.vdd - vds}"
    return [
        f"* one transistor at ID = {ID}, VDS = {vds}: {name}",
        *tech.header(mos),
        device,
        source,
        f"VDD vdd 0 {mos.vdd}",
        reference,
        "EFB fb 0 out ref 1000",
        "RFB fb gdc 1G",
        "CFB gdc 0 1",
        "VIN g gdc DC 0 AC 1",
        ".control",
        "op",
        *spice.operating_point("M1", mos),
        *transcapacitance("M1", mos),
        ".endc",
        ".end",
    ]


# --- the circuit's small-signal model -------------------------------------------------------------------

def transcapacitance(name, mos):
    """Control-block lines that print the PSP model's non-reciprocal part of the capacitance between
    gate and drain, <name>_dcg = Cdg - Cgd of the intrinsic charges (the tables hold Cgd only)."""
    probe = "@" + mos.probe(name)
    return [f"let {name.lower()}_dcg = {probe}[cdg] - {probe}[cgd]", f"print {name.lower()}_dcg"]


def small_signal(f, p, d, *, gds=True, cb=None):
    """Exact analysis of the circuit of Figure 5.33 with small-signal values `p` (gm, gds, cgs, cgd,
    cdd, sth of the whole device; optionally dcg, see `transcapacitance`) and the sized CF, CS and CB: two
    nodes, the gate g and the drain v1 = vo. Returns the gain vo/vtest and the input-referred noise
    current density at the frequencies f. Cgd couples the nodes (the book moves it into CFtot and C1 and
    treats the feedback as one-way), gds is the book's neglected output conductance, and dcg = Cdg - Cgd
    is the non-reciprocal part of the PSP capacitances, which the tables do not hold."""
    f = np.asarray(f, dtype=float)
    s = 2j * np.pi * f
    cb = d["cb"] if cb is None else cb
    g_ds = p["gds"] if gds else 0.0
    G = 1 / R_BIAS
    cdb = p["cdd"] - p["cgd"]
    a11 = G + s * (d["cs"] + p["cgs"] + p["cgd"] + d["cf"])
    a12 = -(G + s * (p["cgd"] + d["cf"]))
    a21 = p["gm"] - s * (p["cgd"] + p.get("dcg", 0.0))
    a22 = g_ds + s * (cdb + cb + p["cgd"])
    det = a11 * a22 - a12 * a21
    gain = -a21 * s * d["cs"] / det
    in_ = np.sqrt(p["sth"]) * np.abs(a11 / det) / np.abs(gain) * 2 * np.pi * f * d["cs"]
    return gain, in_


def book_bandwidth(p, d, cb=None):
    """(5.23) with the circuit's own element values: CFtot / (CF + CS + Cgg) * gm / C1, in Hz."""
    cb = d["cb"] if cb is None else cb
    cftot = d["cf"] + p["cgd"]
    c1 = p["cdd"] + cb
    return cftot / (d["cf"] + d["cs"] + p["cgg"]) * p["gm"] / c1 / (2 * np.pi)


def book_noise(p, f, d):
    """(5.24) with the circuit's own element values: sqrt(4 k T gamma / gm) w (CS + CF + Cgg), A/rtHz."""
    return np.sqrt(p["sth"]) / p["gm"] * 2 * np.pi * f * (d["cs"] + d["cf"] + p["cgg"])


def bandwidth_of(f, gain):
    """Mid-band gain (at 10 MHz) and -3 dB frequency of a gain curve."""
    h = np.abs(gain)
    mid = float(np.exp(np.interp(np.log(1e7), np.log(f), np.log(h))))
    return mid, _crossing(f, h, mid / np.sqrt(2))
