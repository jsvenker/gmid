"""The two-stage OTA of Section 6.3 (Examples 6.7 and 6.8) on IHP SG13G2.

Equations of the book (Section 6.3, p. 364-384), with its errata (6.58 and 6.75 for the slewing
variant):

    (6.60)  beta  = CF / (CF + CS + Cgg1)                          feedback factor (Cn neutralizes Cgd1)
    (6.61)  L0    = beta gm1R1 gm2R2,   (6.62) R1 = 1/(gds1 + gds3), R2 = 1/(gds2 + gds4)
    (6.63)  CLtot = [CL + (1 - beta) CF] (1 + rself2)
    (6.64)  Cself2 = Cdb2 + Cdd4,  rself2 = Cself2 / (CL + (1 - beta) CF)
    (6.65)  C1    = Cgs2 (1 + rself1),   (6.66) Cself1 = Cdd1 + Cdd3, rself1 = Cself1 / Cgs2
    (6.67)  wu1   = beta gm1R1 gm2R2 / [R1 (C1 + Cc (1 + gm2R2)) + R2 (CLtot + Cc)]
    (6.68)  wp2   = gm2 / (C1 + C1 CLtot/Cc + CLtot)
    (6.69)  wp3   = 1/(RZ C1) = gm2/C1
    (6.70)  vod^2 = 2 kT/(beta Cc) gamma1 (1 + gamma3 gm3/(gamma1 gm1))
                  + 2 kT/CLtot [1 +] gamma2 (1 + gamma4 gm4/(gamma2 gm2))
    (6.71)-(6.76) slewing: SR1 = ID1/Cc, SR2 = min(ID1/Cc, ID2/(Cc + CLtot)); the two half circuits slew
                  alike when ID2 > ID1 (1 + CLtot/Cc) (6.73).

The "1 +" in the second term of (6.70) as printed does not agree with the book's own Table 6.7: with
it the noise target needs Cc = 522 fF where the table has 416 fF, without it 424 fF; the exact noise
integral of the small-signal model agrees with the form without it (see `book_noise_forms`).
`Spec.printed_670` selects the printed form, the default is the form that reproduces the book.

The topology (Figure 6.24): first stage M1a,b (input pair, tail current 2 ID1) with the load M3a,b,
second stage M2a,b (common source, current ID2) with the load M4a,b; Miller capacitor CC with the
resistor RZ = 1/gm2 in series, neutralization capacitors Cn = Cgd1 from each input gate to the other
first-stage output. `Config` names the polarities the topology allows:

    p-input  M1, M4 p-channel (the book's circuit), M2, M3 n-channel
    n-input  M1, M4 n-channel, M2, M3 p-channel

Operating points (output common mode VDD/2; the tail source keeps VDD/5 at its terminal):

    M2   VDS = VDD/2, VSB = 0 (source at its rail)      -> VGS2 sets the first-stage output
    M3   VDS = |VGS2|, VSB = 0 (first-stage output is the gate of M2)
    M4   VDS = VDD/2, VSB = 0
    M1   VDS between the tail node and the first-stage output; p-channel: bulk at the source (VSB = 0),
         n-channel: bulk at VSS, VSB = voltage of the tail node.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy import signal

import _folded_cascode as fc  # the generic parts of the OTA bench: Middlebrook's formula, the crossing, settling, noise integral
from bookkit import spice, tech

KB = tech.kB
ROLES = ("M1", "M2", "M3", "M4")
G_AXIS = np.arange(2.0, 30.0001, 0.05)  # the gm/ID axis the lookups of one device are tabulated on
CONSISTENT_PASSES = 24  # rounds of the step sequence at every point of a sweep that finds its own self-loading
GM_ID_NOMINAL = {"M1": 15.0, "M2": 20.0}  # the first guesses of the iterations (the book's neighbourhood)


# --- configurations ----------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Config:
    """One assignment of devices to the four roles of Figure 6.24 (names of tech.DEVICES)."""

    name: str
    m1: str
    m2: str
    m3: str
    m4: str

    def device_name(self, role: str) -> str:
        return {"M1": self.m1, "M2": self.m2, "M3": self.m3, "M4": self.m4}[role]

    def device(self, role: str, corner: str = "tt", temperature: int = 27):
        return tech.device(self.device_name(role), corner, temperature)

    @property
    def n_input(self) -> bool:
        return self.m1.endswith("nmos")

    @property
    def vdd(self) -> float:
        return self.device("M1").vdd

    @property
    def devices(self):
        return [self.device(r) for r in ROLES]


def configuration(polarity: str = "p", family: str = "lv", rf=()) -> Config:
    """The topology with the input pair of the given polarity ("p": the book's circuit; "n"), in the
    family "lv" or "hv"; `rf` lists the roles (of "M1".."M4") that use the RF variant of their device."""
    other = "n" if polarity == "p" else "p"
    names = {"M1": polarity, "M4": polarity, "M2": other, "M3": other}
    full = {}
    for role, pol in names.items():
        stem = f"sg13_{family}_rf_" if role in rf else f"sg13_{family}_"
        full[role] = f"{stem}{pol}mos"
    label = f"{polarity}-input"
    if rf:
        label += " (RF " + ", ".join(sorted(rf)) + ")"
    if family != "lv":
        label += f" {family.upper()}"
    return Config(label, full["M1"], full["M2"], full["M3"], full["M4"])


P_INPUT = configuration("p")
N_INPUT = configuration("n")


# --- the specification and the design decisions of the book ---------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Spec:
    """Table 6.6 and the decisions of Example 6.7."""

    ts: float = 5e-9  # settling time
    ed: float = 1e-3  # dynamic settling error
    vod_noise: float = 400e-6  # total integrated differential output noise, V rms
    FO: float = 0.5
    G: float = 2.0
    L0_min: float = 50.0
    pole_ratio: float = 6.0  # wp2/wu1 (the book's first iteration: PM about 80 degrees)
    gm3_gm1: float = 1.0
    gm4_gm2: float = 0.5
    gamma: float | None = None  # None: the thermal noise factor of every transistor from the tables at its bias;
    #                             the book assumes 0.8 for all of them
    T: float = 300.15  # K, the tables' 27 C
    printed_670: bool = False  # the "1 +" in the second term of (6.70) as printed, see the module docstring
    cn_loads: bool = True  # the neutralization capacitors Cn = Cgd1 add to the input capacitance (6.60) and to the
    #                        first-stage output node (6.66); the book leaves them out, which makes its loop gain too high

    @property
    def fu1(self) -> float:
        """(6.11), (6.12): first-order estimate of the unity-gain frequency of the loop, Hz."""
        return math.log(1 / self.ed) / (2 * math.pi * self.ts)

    @property
    def beta_max(self) -> float:
        return 1 / (1 + self.G)


# --- the lookups of one device at its bias along gm/ID --------------------------------------------------------


class RoleTable:
    """What the design needs of one device at a fixed length and bias (VDS, VSB), tabulated along gm/ID.

    The book calls `lookup` with the vectors of its sweeps; here each quantity is looked up once on
    `G_AXIS` and the sweeps interpolate linearly in it. Cross lookups by the transit frequency follow the
    book: `gm_id_from("wt", w)` is lookup(dev, 'GM_ID', 'GM_CGG', w): the weak-inversion side of the
    maximum of gm/Cgg, NaN where the device does not reach w; "wti" is the same with gm/Cgs.
    """

    _names = {
        "gm_gds": "GM_GDS", "wt": "GM_CGG", "wti": "GM_CGS", "cdd_gm": "CDD_GM", "cgd_gm": "CGD_GM", "cgg_gm": "CGG_GM",
        "cgs_gm": "CGS_GM", "jd": "ID_W", "vdsat": "VDSAT", "gmb_gm": "GMB_GM", "vt": "VT", "css_gm": "CSS_GM",
        "sth_gm": "STH_GM", "sfl_gm": "SFL_GM", "cgd_cgg": "CGD_CGG",
    }

    def __init__(self, mos, L: float, vds: float, vsb: float):
        self.mos, self.L, self.vds, self.vsb = mos, L, vds, vsb
        self.g = G_AXIS
        at = dict(L=L, VDS=vds, VSB=vsb)
        self._at = at
        self._data = {}
        self._temp = mos.TEMP
        self._inverse = {}

    def _get(self, name):
        if name not in self._data:
            if name == "gamma":
                values = self.mos.lookup("STH_GM", GM_ID=self.g, **self._at) / (4 * KB * self._temp)
            elif name == "vgs":
                values = self.mos.lookup_vgs(GM_ID=self.g, **self._at)
            else:
                values = self.mos.lookup(self._names[name], GM_ID=self.g, **self._at)
            self._data[name] = np.asarray(values, dtype=float)
        return self._data[name]

    def at(self, name: str, gm_id):
        """The quantity at gm/ID values (NaN outside the range the device reaches)."""
        y = self._get(name)
        ok = np.isfinite(y)
        if not ok.any():
            return np.full(np.shape(gm_id), np.nan)
        return np.interp(gm_id, self.g[ok], y[ok], left=np.nan, right=np.nan)

    def gm_id_from(self, name: str, value):
        """gm/ID at which the transit frequency (`name` "wt" or "wti", rad/s) has the value; NaN if not reached."""
        if name not in self._inverse:
            y = self._get(name)
            ok = np.isfinite(y)
            if not ok.any():
                self._inverse[name] = None
            else:
                g, y = self.g[ok], y[ok]
                top = int(np.argmax(y))
                g, y = g[top:], y[top:]
                keep = np.concatenate(([True], np.diff(y) < 0))  # strictly falling along the weak-inversion side
                self._inverse[name] = (g[keep][::-1], y[keep][::-1])
        if self._inverse[name] is None:
            return np.full(np.shape(value), np.nan)
        g, y = self._inverse[name]
        return np.interp(value, y, g, left=np.nan, right=np.nan)

    def lookup(self, out: str, **kw):
        """A lookup of the device at this bias, by any ratio (the book's lookup)."""
        return self.mos.lookup(out, **self._at, **kw)


def bias_conditions(cfg: Config, gm_id2: float, L: dict, corner: str = "tt", temperature: int = 27) -> dict:
    """(VDS, VSB) of each role (module docstring) for a second-stage gm/ID of `gm_id2`, and the DC
    voltages that follow: `vo1` (first-stage output), `vs` (tail node), `vout`."""
    vdd = cfg.vdd
    vout = vdd / 2
    vtail = vdd / 5
    m2 = cfg.device("M2", corner, temperature)
    vgs2 = float(m2.lookup_vgs(GM_ID=gm_id2, L=L["M2"], VDS=vout, VSB=0.0))
    if np.isnan(vgs2):
        vgs2 = 0.45
    if cfg.n_input:
        vo1 = vdd - vgs2  # p-channel second stage
        vs = vtail
        cond = {"M1": (vo1 - vs, vs), "M2": (vout, 0.0), "M3": (vdd - vo1, 0.0), "M4": (vout, 0.0)}
    else:
        vo1 = vgs2
        vs = vdd - vtail
        cond = {"M1": (vs - vo1, 0.0), "M2": (vout, 0.0), "M3": (vo1, 0.0), "M4": (vout, 0.0)}
    cond["vo1"], cond["vs"], cond["vout"] = vo1, vs, vout
    return cond


def role_tables(cfg: Config, L: dict, cond: dict, corner: str = "tt", temperature: int = 27) -> dict:
    """`RoleTable` of each role of `cfg` at lengths `L` (dict by role) and bias `cond` (`bias_conditions`)."""
    return {r: RoleTable(cfg.device(r, corner, temperature), L[r], *cond[r]) for r in ROLES}


def lengths(cfg: Config, Lp: float, Ln: float) -> dict:
    """The book's grouping: M1 and M4 share a length, M2 and M3 the other (the p-channel devices Lp, the n-channel Ln)."""
    pairs = {"p": Lp, "n": Ln}
    out = {}
    for role in ROLES:
        out[role] = pairs[cfg.device_name(role)[-4]]  # "...pmos" -> "p"
    return out


# --- the two-dimensional sweep of Example 6.7 ---------------------------------------------------------------------


def self_loading(spec: Spec, t: dict, gm1, gm2, g1, g2, beta, CF, CL, Cgs2):
    """(rself1, rself2) of the devices sized for the transconductances gm1, gm2 at gm/ID values g1, g2
    (numbers or arrays): (6.66) and (6.64) with Cdb2 = Cdd2 - Cgd2, since the gate-drain capacitance of M2
    is part of CC; with `spec.cn_loads` the neutralization capacitors Cn = Cgd1 count in Cself1."""
    gm3, gm4 = gm1 * spec.gm3_gm1, gm2 * spec.gm4_gm2
    cdd1 = gm1 * t["M1"].at("cdd_gm", g1)
    cdd3 = gm3 * t["M3"].at("cdd_gm", g1 * spec.gm3_gm1)
    cn = gm1 * t["M1"].at("cgd_gm", g1) if spec.cn_loads else 0.0
    cdb2 = gm2 * (t["M2"].at("cdd_gm", g2) - t["M2"].at("cgd_gm", g2))
    cdd4 = gm4 * t["M4"].at("cdd_gm", g2 * spec.gm4_gm2)
    return (cdd1 + cdd3 + cn) / Cgs2, (cdb2 + cdd4) / (CL + (1 - beta) * CF)


def two_stage(spec: Spec, t: dict, beta_rel, ratio, rho: float, rself=None, passes: int | None = None) -> dict:
    """The book's `two_stage` for a grid of feedback factors (columns, `beta_rel` = beta/beta_max) and load
    ratios CLtot/CC (rows, `ratio`): steps 3a to 3f of Section 6.3.2 with the design decisions of `spec` and
    the secondary ratio rho = Cgs2/CC.

    a. CC from the noise (6.70), which fixes CLtot, CF, CS, CL, Cgs2, C1 and Cgg1 (6.60, 6.63, 6.65);
    b. gm1 from (6.67) for wu1, with the gmR products of the gains of the lookups (the book's Matlab takes
       gmR = sqrt(L0/beta) from the specification);
    c. (gm/ID)1 from gm1 and Cgg1 (the transit frequency of M1), which fixes ID1;
    d. gm2 from (6.68) for wp2;  e. (gm/ID)2 from gm2 and Cgs2, which fixes ID2;  f. ID1 + ID2.

    `rself` = (rself1, rself2) fixes the self-loading of all points, as in the book's iteration (None, the
    default: every point of the grid finds its own, from the devices sized for it, so the minimum of the grid
    is the converged design). The thermal-noise factors, the gains and the self-loading depend on the gm/ID
    values of the same point: `passes` rounds of the step sequence settle them (the book fixes gamma = 0.8).
    Returns arrays of shape (rows, columns), NaN where a point has no solution.
    """
    beta = np.asarray(beta_rel, dtype=float)[None, :] * spec.beta_max
    r = np.asarray(ratio, dtype=float)[:, None]
    wu1 = 2 * math.pi * spec.fu1
    wp2 = spec.pole_ratio * wu1
    kT = KB * spec.T
    gm31, gm42 = spec.gm3_gm1, spec.gm4_gm2
    consistent = rself is None
    passes = passes or (CONSISTENT_PASSES if consistent else 12)
    shape = np.broadcast(beta, r).shape
    g1 = np.full(shape, GM_ID_NOMINAL["M1"])
    g2 = np.full(shape, GM_ID_NOMINAL["M2"])
    r1 = np.full(shape, 0.3 if consistent else rself[0])
    r2 = np.full(shape, 0.3 if consistent else rself[1])
    for _ in range(passes):
        if spec.gamma is None:
            gam1, gam2 = t["M1"].at("gamma", g1), t["M2"].at("gamma", g2)
            gam3, gam4 = t["M3"].at("gamma", g1 * gm31), t["M4"].at("gamma", g2 * gm42)
        else:
            gam1 = gam2 = gam3 = gam4 = spec.gamma
        a1 = 1 / (1 / t["M1"].at("gm_gds", g1) + gm31 / t["M3"].at("gm_gds", g1 * gm31))  # gm1 R1 (6.62)
        a2 = 1 / (1 / t["M2"].at("gm_gds", g2) + gm42 / t["M4"].at("gm_gds", g2 * gm42))  # gm2 R2
        noise = (gam1 / beta) * (1 + gam3 / gam1 * gm31) + (1 / r) * ((1 if spec.printed_670 else 0) + gam2 * (1 + gam4 / gam2 * gm42))
        Cc = 2 * kT / spec.vod_noise**2 * noise  # (6.70) for CC
        CLtot = r * Cc
        CF = CLtot / ((1 + r2) * (spec.FO * spec.G + 1 - beta))  # (6.63) with CL = FO G CF
        CS = spec.G * CF
        CL = spec.FO * CS
        with np.errstate(invalid="ignore", divide="ignore"):
            Cin = CF * (1 / beta - 1 - spec.G)  # (6.60): CF + CS + Cin = CF/beta
            Cgg1 = Cin / (1 + t["M1"].at("cgd_cgg", g1)) if spec.cn_loads else Cin  # Cin = Cgg1 + Cn with Cn = Cgd1
        Cgs2 = rho * Cc
        C1 = Cgs2 * (1 + r1)
        gm2 = wp2 * (C1 + C1 * r + CLtot)  # (6.68), CLtot/Cc = r
        with np.errstate(invalid="ignore", divide="ignore"):
            den = beta * a1 * a2 / wu1 - a2 * (CLtot + Cc) / gm2
            gm1 = np.where(den > 0, a1 * (C1 + Cc * (1 + a2)) / den, np.nan)  # (6.67) solved for gm1
            new1 = t["M1"].gm_id_from("wt", gm1 / np.where(Cgg1 > 0, Cgg1, np.nan))
            new2 = t["M2"].gm_id_from("wti", gm2 / Cgs2)
        g1 = np.where(np.isfinite(new1), new1, g1)
        g2 = np.where(np.isfinite(new2), new2, g2)
        ok = np.isfinite(new1) & np.isfinite(new2)
        if consistent:
            n1, n2 = self_loading(spec, t, gm1, gm2, g1, g2, beta, CF, CL, Cgs2)
            r1 = np.where(np.isfinite(n1), 0.5 * (r1 + n1), r1)
            r2 = np.where(np.isfinite(n2), 0.5 * (r2 + n2), r2)
    nan = np.where(ok, 1.0, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ID1, ID2 = gm1 / g1 * nan, gm2 / g2 * nan
    full = lambda x: np.broadcast_to(x, shape) * nan
    return {
        "beta": full(beta), "beta_rel": full(beta / spec.beta_max), "ratio": full(r), "rho": rho,
        "Cc": full(Cc), "CLtot": full(CLtot), "CF": full(CF), "CS": full(CS), "CL": full(CL), "Cgg1": full(Cgg1),
        "Cgs2": full(Cgs2), "C1": full(C1), "gm1": gm1 * nan, "gm2": gm2 * nan, "gm_id1": g1 * nan, "gm_id2": g2 * nan,
        "ID1": ID1, "ID2": ID2, "ID": ID1 + ID2, "gm1R1": a1 * nan, "gm2R2": a2 * nan, "L0": full(beta) * a1 * a2 * nan,
        "gamma1": full(gam1), "gamma2": full(gam2), "gamma3": full(gam3), "gamma4": full(gam4),
        "rself1": r1 * nan, "rself2": r2 * nan,
    }


def point_of(grid: dict, k) -> dict:
    """The values of a sweep result at the index `k` as floats."""
    return {key: float(np.asarray(grid[key])[k]) for key in grid if key != "rho"} | {"rho": float(grid["rho"])}


def default_grids(beta_rel=None, ratio=None):
    """The sweep ranges of Example 6.7 (the book's figures: beta/beta_max from 0.4 to 0.95 and CLtot/CC from 0.2 to 1.5)."""
    beta_rel = np.linspace(0.4, 0.95, 111) if beta_rel is None else np.asarray(beta_rel, dtype=float)
    ratio = np.linspace(0.2, 1.5, 105) if ratio is None else np.asarray(ratio, dtype=float)
    return beta_rel, ratio


def _minimum(grid: dict, L0_req, slew: bool = False):
    """Index of the minimum of ID1 + ID2 among the points whose L0 is at least `L0_req` (None: all) and, with `slew`,
    that satisfy (6.73), or None."""
    cost = grid["ID"] if L0_req is None else np.where(grid["L0"] >= L0_req, grid["ID"], np.nan)
    if slew:
        cost = np.where(slewing_ok(grid), cost, np.nan)
    if not np.isfinite(cost).any():
        return None
    return tuple(int(i) for i in np.unravel_index(int(np.nanargmin(cost)), cost.shape))


def optimize(cfg: Config, spec: Spec, L: dict, rho: float, beta_rel=None, ratio=None, L0_req: float | None = None,
             corner: str = "tt", temperature: int = 27, bias_rounds: int = 4, rself=None, slew: bool = False) -> dict:
    """Example 6.7 for one assignment of devices and lengths: the minimum of ID1 + ID2 over the sweep. By default
    every point carries its own self-loading (`two_stage`), so that the minimum is the design on which the
    book's iteration converges; `rself` = (rself1, rself2) fixes the self-loading of the whole sweep instead (one
    round of the book's outer iteration, `book_iteration`). The bias of the devices (VGS2 sets the first-stage
    output, hence VDS of M3 and M1) follows the gm/ID of the second stage at the minimum, for up to `bias_rounds`
    rounds. `L0_req` leaves out the points whose low-frequency loop gain (6.61) is below it: the book picks the
    lengths so that the L0 specification holds and does not impose it on the sweep; `slew` keeps only the points that satisfy (6.73).

    Returns the minimum (`point`, its index `k` in `grid`, the `tables` and bias `cond` used), or
    {"feasible": False}.
    """
    beta_rel, ratio = default_grids(beta_rel, ratio)
    gm_id2_ref = GM_ID_NOMINAL["M2"]
    for _ in range(bias_rounds):
        cond = bias_conditions(cfg, gm_id2_ref, L, corner, temperature)
        t = role_tables(cfg, L, cond, corner, temperature)
        grid = two_stage(spec, t, beta_rel, ratio, rho, rself)
        k = _minimum(grid, L0_req, slew)
        if k is None:
            return {"feasible": False, "cfg": cfg, "L": L, "rho": rho}
        moved = abs(float(grid["gm_id2"][k]) - gm_id2_ref)
        gm_id2_ref = float(grid["gm_id2"][k])
        if moved < 0.02:
            break
    edge = k[0] in (0, len(ratio) - 1) or k[1] in (0, len(beta_rel) - 1)
    return {"feasible": True, "cfg": cfg, "L": L, "rho": rho, "spec": spec, "point": point_of(grid, k), "grid": grid, "k": k,
            "cond": cond, "tables": t, "beta_rel_axis": beta_rel, "ratio_axis": ratio, "at_edge": bool(edge), "L0_req": L0_req,
            "corner": corner, "temperature": temperature, "rself": rself, "slew": slew}


def implied_self_loading(opt: dict):
    """(rself1, rself2) of the devices sized for the minimum of `opt`: what the next round of the iteration assumes."""
    p = opt["point"]
    r1, r2 = self_loading(opt["spec"], opt["tables"], p["gm1"], p["gm2"], p["gm_id1"], p["gm_id2"], p["beta"], p["CF"], p["CL"], p["Cgs2"])
    return float(r1), float(r2)


def book_iteration(cfg: Config, spec: Spec, L: dict, rho: float, beta_rel=None, ratio=None, iterations: int = 11,
                   L0_req: float | None = None, corner: str = "tt", temperature: int = 27) -> dict:
    """The book's outer iteration on the self-loading (Example 6.7, Figure 6.27): start with rself1 = rself2 = 0
    for every point, find the minimum of ID1 + ID2, compute the self-loading of the devices sized for it, and
    run the sweep again with those values. `history` holds, round by round, the values assumed and the minimum
    found; `first` the first round (the book's Figures 6.25 and 6.26, which have no self-loading) and `final`
    the last one, the design."""
    beta_rel, ratio = default_grids(beta_rel, ratio)
    rself = (0.0, 0.0)
    history, first, opt = [], None, None
    for _ in range(iterations):
        opt = optimize(cfg, spec, L, rho, beta_rel, ratio, L0_req, corner, temperature, rself=rself)
        if not opt["feasible"]:
            return {"feasible": False, "cfg": cfg, "L": L, "rho": rho, "history": history}
        p = opt["point"]
        implied = implied_self_loading(opt)
        history.append({"rself1": rself[0], "rself2": rself[1], "ID": p["ID"], "ID1": p["ID1"], "ID2": p["ID2"], "beta_rel": p["beta_rel"],
                        "ratio": p["ratio"], "gm_id1": p["gm_id1"], "gm_id2": p["gm_id2"], "implied": implied})
        first = first or opt
        rself = implied
    return {"feasible": True, "cfg": cfg, "L": L, "rho": rho, "history": history, "first": first, "final": opt, "rself": rself}


def slewing_ok(grid: dict):
    """(6.73): the two half circuits slew alike when ID2 > ID1 (1 + CLtot/CC); a boolean array over the sweep."""
    with np.errstate(invalid="ignore"):
        return grid["ID2"] > grid["ID1"] * (1 + grid["ratio"])


# --- the choice of lengths and devices ------------------------------------------------------------------------------

LENGTHS = {"lv": (0.13, 0.15, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0),
           "hv": (0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0)}  # um: the tabulated lengths the search may use
COARSE_GRIDS = (np.linspace(0.4, 0.95, 56), np.linspace(0.2, 1.5, 53))  # the sweep of the searches (default_grids: finer)


def usable_lengths(cfg: Config, role: str, family: str = "lv") -> list:
    """The lengths (m) of the search that the device of `role` offers."""
    lmin = cfg.device(role).lmin
    return [l * 1e-6 for l in LENGTHS[family] if l * 1e-6 >= lmin - 1e-12]


def grouped_scan(cfg: Config, spec: Spec, rho: float, L0_req: float | None, lp, ln, grids=COARSE_GRIDS) -> dict:
    """The book's grouping of lengths (p-channel devices `lp[i]`, n-channel devices `ln[j]`; metres): the minimum
    ID1 + ID2 (A, NaN where no point of the sweep meets `L0_req`) and its L0, as arrays over (lp, ln)."""
    current = np.full((len(lp), len(ln)), np.nan)
    loop_gain = np.full_like(current, np.nan)
    for i, a in enumerate(lp):
        for j, b in enumerate(ln):
            o = optimize(cfg, spec, lengths(cfg, a, b), rho, *grids, L0_req)
            if o["feasible"]:
                current[i, j], loop_gain[i, j] = o["point"]["ID"], o["point"]["L0"]
    return {"lp": np.asarray(lp), "ln": np.asarray(ln), "ID": current, "L0": loop_gain}


def free_search(cfg: Config, spec: Spec, rho: float, L0_req: float | None, start: dict, family: str = "lv",
                grids=COARSE_GRIDS, sweeps: int = 4, score=None) -> dict:
    """Coordinate search over the four lengths separately (every move changes one length to another tabulated
    one; the search stops when no move lowers the score by more than 0.05 uA). The score is the total current
    ID1 + ID2 of the minimum of the sweep, or `score(opt)` (for example `noise_corrected_current`). Returns the
    lengths, the minimum (`optimize` result at the search grids), its score and the number of evaluations."""
    def value(L):
        o = optimize(cfg, spec, L, rho, *grids, L0_req)
        if not o["feasible"]:
            return math.inf, o
        return (o["point"]["ID"] if score is None else score(o)), o

    L = dict(start)
    best, opt = value(L)
    evaluations = 1
    for _ in range(sweeps):
        moved = False
        for role in ROLES:
            for l in usable_lengths(cfg, role, family):
                if abs(l - L[role]) < 1e-12:
                    continue
                trial = {**L, role: l}
                v, o = value(trial)
                evaluations += 1
                if v < best - 0.05e-6:
                    best, opt, L, moved = v, o, trial, True
        if not moved:
            break
    return {"L": L, "opt": opt, "score": best, "evaluations": evaluations}


def rf_assignments():
    """Every assignment of the standard and the RF variant to the four roles, as the tuples of roles that use the RF variant."""
    return [tuple(r for i, r in enumerate(ROLES) if mask >> i & 1) for mask in range(16)]


# --- the sized circuit: Example 6.8 -----------------------------------------------------------------------------------


def size(cfg: Config, spec: Spec, opt: dict, scale: float = 1.0, corner: str = "tt", temperature: int = 27) -> dict:
    """Example 6.8: the widths from the current densities (ID/W of each device at its gm/ID, length and bias), the
    neutralization capacitance Cn = Cgd1, the explicit compensation capacitance CCadd = CC - Cgd2 (the gate-drain
    capacitance of M2 is already a Miller capacitance) and RZ = 1/gm2.

    `opt` is the result of `optimize`. `scale` multiplies all currents, widths and capacitances (the noise scaling
    of Section 6.1.2: the frequency response stays, the noise power goes as 1/scale).
    Returns the devices (`devices`: ID, gm/ID, L, W, fingers, VGS, VDS, VSB...) and the passive components.
    """
    p, cond, L = opt["point"], opt["cond"], opt["L"]
    gm_id = {"M1": p["gm_id1"], "M2": p["gm_id2"], "M3": p["gm_id1"] * spec.gm3_gm1, "M4": p["gm_id2"] * spec.gm4_gm2}
    ids = {"M1": p["ID1"] * scale, "M2": p["ID2"] * scale, "M3": p["ID1"] * scale, "M4": p["ID2"] * scale}
    devices = {}
    for role in ROLES:
        mos = cfg.device(role, corner, temperature)
        vds, vsb = cond[role]
        at = dict(GM_ID=gm_id[role], L=L[role], VDS=vds, VSB=vsb)
        jd = float(mos.lookup("ID_W", **at))
        W = ids[role] / jd
        devices[role] = {"device": mos.name, "ID": ids[role], "gm_id": gm_id[role], "gm": gm_id[role] * ids[role], "L": L[role], "W": W,
                         "ng": mos.fingers(W), "jd": jd, "VGS": float(mos.lookup_vgs(**at)), "VDS": vds, "VSB": vsb}
    cgd1 = devices["M1"]["W"] * float(cfg.device("M1", corner, temperature).lookup("CGD_W", GM_ID=gm_id["M1"], L=L["M1"], VDS=cond["M1"][0], VSB=cond["M1"][1]))
    cgd2 = devices["M2"]["W"] * float(cfg.device("M2", corner, temperature).lookup("CGD_W", GM_ID=gm_id["M2"], L=L["M2"], VDS=cond["M2"][0], VSB=cond["M2"][1]))
    Cc = p["Cc"] * scale
    return {
        "cfg": cfg, "spec": spec, "devices": devices, "cond": cond, "point": p, "scale": scale, "corner": corner, "temperature": temperature,
        "ID1": ids["M1"], "ID2": ids["M2"], "Cc": Cc, "CS": p["CS"] * scale, "CF": p["CF"] * scale, "CL": p["CL"] * scale,
        "CLtot": p["CLtot"] * scale, "Cn": cgd1, "Cgd2": cgd2, "CCadd": Cc - cgd2, "RZ": 1 / devices["M2"]["gm"], "beta": p["beta"],
    }


def area(d: dict) -> float:
    """Gate area of the eight transistors (two half circuits), m^2."""
    return 2 * sum(x["W"] * x["L"] for x in d["devices"].values())


def dc_levels(d: dict) -> dict:
    """The DC voltages of the design from the lookups: `vs` the tail node, `vg1` the common mode of the input
    (the gates of M1a,b), `vo1` the first-stage output, `vb1` and `vb2` the gates of M3 and M4."""
    cfg, dev, cond = d["cfg"], d["devices"], d["cond"]
    vdd = cfg.vdd
    vgs = {r: dev[r]["VGS"] for r in ROLES}
    if cfg.n_input:
        vg1, vb1, vb2 = cond["vs"] + vgs["M1"], vdd - vgs["M3"], vgs["M4"]
    else:
        vg1, vb1, vb2 = cond["vs"] - vgs["M1"], vgs["M3"], vdd - vgs["M4"]
    return {"vdd": vdd, "vout": cond["vout"], "vs": cond["vs"], "vo1": cond["vo1"], "vg1": vg1, "vb1": vb1, "vb2": vb2}


def device_values(d: dict) -> dict:
    """What the lookups say about each sized device at its design bias: small-signal parameters, capacitances
    and noise (for the comparison with ngspice's operating point)."""
    cfg, corner, temperature = d["cfg"], d["corner"], d["temperature"]
    out = {}
    for role, x in d["devices"].items():
        mos = cfg.device(role, corner, temperature)
        at = dict(GM_ID=x["gm_id"], L=x["L"], VDS=x["VDS"], VSB=x["VSB"])
        W = x["W"]
        get = lambda name: float(mos.lookup(name, **at))
        gm = x["gm"]
        out[role] = {
            "id": x["ID"], "gm": gm, "gds": gm / get("GM_GDS"), "gmb": gm * get("GMB_GM"), "vdsat": get("VDSAT"), "vth": get("VT"),
            "vgs": x["VGS"], "vds": x["VDS"], "vsb": x["VSB"],
            "cgg": W * get("CGG_W"), "cgs": W * get("CGS_W"), "cgd": W * get("CGD_W"), "cdd": W * get("CDD_W"), "css": W * get("CSS_W"),
            "sth": W * get("STH_W"), "sfl": W * get("SFL_W"), "gamma": get("STH_GM") / (4 * KB * mos.TEMP), "fT": get("GM_CGG") / (2 * math.pi),
            "gm_gds": get("GM_GDS"),
        }
    return out


# --- ngspice: the sized OTA in its capacitive feedback network --------------------------------------------------------

RB = 1e9  # gate bias resistors of the input pair: they only set the DC level (the book uses 50 MOhm)
CMFB_GAIN = 1000.0  # ideal common-mode feedback: a controlled source on the gates of M3a,b


def circuit(d: dict, *, loop: str | None = None, drive: str = "0", biases: dict | None = None) -> list[str]:
    """The fully differential OTA of Figure 6.24 with the compensation of Figure 6.29, in the feedback network
    of Figure 6.1, as netlist lines (no analyses).

    Ideal parts, as in the book's simulation: the tail current source (2 ID1), the bias voltages (from the
    lookups; VB2 is a fixed source), the balun at the input (VSD, with the sources of CS at +-VSD/2) and the
    common-mode feedback, a controlled source that moves the gates of M3a,b (VB1) until the output common mode
    is VDD/2 at DC; it sits behind a 1 GOhm / 1 F integrator and is open at every frequency of the analyses.

    Node names: outa, outb (outputs), ga, gb (gates of M1a,b), o1a, o1b (first-stage outputs, the gates of M2a,b),
    ca, cb (between CCadd and RZ), tail. The second stage inverts as the first does, so outa follows ga:
    the feedback capacitor CF of the input at ga comes from outb (and the neutralization capacitor Cn of ga
    goes to o1b, which moves against o1a). `loop` = None: the plain network; "v" or "i": the loop of each half
    circuit is opened at CF, between the node aa (ab) on the side of the output and the gate ga (gb), by a
    source VPA (VPB) of 0 V DC, and driven for Middlebrook's measurement with a differential-mode injection:
    "v" a series voltage (AC +1 in the one loop, -1 in the other), "i" a current into aa and ab (+1 A, -1 A).
    `drive` is the value of the source VSD (e.g. "PULSE(0 10m 1n 20p 20p 1 2)", "AC 1" or "0").
    """
    cfg, dev = d["cfg"], d["devices"]
    lv = dc_levels(d)
    bias = {**lv, **(biases or {})}
    mos = {r: cfg.device(r, d["corner"], d["temperature"]) for r in ROLES}
    n = cfg.n_input
    # rails: tail source side; M2/M3 source rail; M4 source rail
    rail23, rail4 = ("vdd", "0") if n else ("0", "vdd")
    bulk1 = "0" if n else "tail"
    lines = list(tech.header(*{id(m): m for m in mos.values()}.values()))
    lines += [f"VDD vdd 0 {lv['vdd']}", f"ITAIL {'tail 0' if n else 'vdd tail'} DC {2 * d['ID1']:.6g}"]
    for side, g, o1, o1x, out, ca in (("a", "ga", "o1a", "o1b", "outa", "ca"), ("b", "gb", "o1b", "o1a", "outb", "cb")):
        x = dev
        lines += [
            mos["M1"].instance(f"M1{side}", o1, g, "tail", bulk1, W=x["M1"]["W"], L=x["M1"]["L"], ng=x["M1"]["ng"]),
            mos["M3"].instance(f"M3{side}", o1, "vb1", rail23, rail23, W=x["M3"]["W"], L=x["M3"]["L"], ng=x["M3"]["ng"]),
            mos["M2"].instance(f"M2{side}", out, o1, rail23, rail23, W=x["M2"]["W"], L=x["M2"]["L"], ng=x["M2"]["ng"]),
            mos["M4"].instance(f"M4{side}", out, "vb2", rail4, rail4, W=x["M4"]["W"], L=x["M4"]["L"], ng=x["M4"]["ng"]),
            f"CC{side} {o1} {ca} {d['CCadd']:.6g}", f"RZ{side} {ca} {out} {d['RZ']:.6g}",
            f"CN{side} {g} {o1x} {d['Cn']:.6g}",
            f"CL{side} {out} 0 {d['CL']:.6g}",
        ]
    lines += [f"VB2 vb2 0 {bias['vb2']:.6g}", f"VB1N vb1n 0 {bias['vb1']:.6g}", f"VCMIN vcmin 0 {bias['vg1']:.6g}", f"VCMREF cmref 0 {bias['vout']:.6g}",
              # ideal CMFB behind an integrator: sets the DC solution, is open at every signal frequency
              "ECM1 cmh 0 outa 0 0.5", "ECM2 cms cmh outb 0 0.5", f"ECMFB fb vb1n cms cmref {-CMFB_GAIN:g}",
              "RCM fb vb1 1G noisy=0", "CCM vb1 0 1",
              f"RBA ga vcmin {RB:.3g} noisy=0", f"RBB gb vcmin {RB:.3g} noisy=0"]
    lines += [f"VSD sd 0 {drive}", "ESP sp 0 sd 0 0.5", "ESM sm 0 sd 0 -0.5", f"CSA sp ga {d['CS']:.6g}", f"CSB sm gb {d['CS']:.6g}"]
    if loop is None:
        lines += [f"CFA outb ga {d['CF']:.6g}", f"CFB outa gb {d['CF']:.6g}"]
    else:
        v_ac, i_ac = (1, 0) if loop == "v" else (0, 1)
        lines += [f"CFA outb aa {d['CF']:.6g}", f"CFB outa ab {d['CF']:.6g}",
                  f"VPA aa ga DC 0 AC {v_ac}", f"VPB ab gb DC 0 AC {-v_ac}",
                  f"IA 0 aa DC 0 AC {i_ac}", f"IB 0 ab DC 0 AC {-i_ac}"]
    lines += [f".nodeset v(o1a)={lv['vo1']:.4g} v(o1b)={lv['vo1']:.4g} v(outa)={lv['vout']:.4g} v(outb)={lv['vout']:.4g} v(tail)={lv['vs']:.4g} v(vb1)={lv['vb1']:.4g}"]
    return lines


def operating_point_lines(d: dict, sides=("a",)) -> list[str]:
    """Control lines that print every device's operating point (m1a_gm, m2a_id, ...), after an `op`."""
    lines = []
    for side in sides:
        for role in ROLES:
            lines += spice.operating_point(f"{role}{side}", d["cfg"].device(role, d["corner"], d["temperature"]))
    return lines


STEP = "PULSE(0 10m 1n 20p 20p 1 2)"  # differential input step of the transient simulation (10 mV, as the book's)
T_STEP = 1e-9 + 10e-12  # time of the step's mid-point
NODES = ("outa", "outb", "o1a", "o1b", "tail", "vb1", "vb2", "ga", "gb")


def simulate_op(name: str, d: dict):
    """DC operating point of the plain network: every device of the a side (m1a_gm, ...), the node voltages
    (v(outa), ...) and the supply current (i(vdd))."""
    deck = ["* two-stage OTA: operating point", *circuit(d), ".control", "op", *operating_point_lines(d),
            *[f"print v({n})" for n in NODES], "print i(vdd)", ".endc", ".end"]
    return spice.run(name, deck)


def simulate_loop_gain(name: str, d: dict, points: int = 40, fstart: float = 1e4, fstop: float = 1e11) -> dict:
    """Differential-mode loop gain of the OTA in its feedback network by Middlebrook's double injection (two ac
    runs, `circuit(loop="v")` and `circuit(loop="i")`): returns the frequency vector, T, Tv, Ti, the low-frequency
    gain (at `fstart`, which must lie above the pole of the gate bias resistors, 1/(2 pi RB Cin) = some hundred hertz),
    the unity-gain frequency and the phase margin."""
    raw = {}
    for mode in ("v", "i"):
        deck = [f"* two-stage OTA: loop gain, {mode} injection", *circuit(d, loop=mode, drive="DC 0 AC 0"),
                ".control", "op", f"ac dec {points} {fstart:g} {fstop:g}",
                f"write {name}_{mode}.raw v(aa) v(ga) i(vpa)", ".endc", ".end"]
        raw[mode] = spice.run(f"{name}_{mode}", deck).raw(f"{name}_{mode}.raw")
    f = raw["v"]["frequency"].real
    tv = -raw["v"]["v(aa)"] / raw["v"]["v(ga)"]
    ir = raw["i"]["i(vpa)"]
    ti = (1 - ir) / ir
    t = fc.loop_gain(tv, ti)
    fu, pm = fc.unity_crossing(f, t)
    return {"f": f, "T": t, "Tv": tv, "Ti": ti, "T0": float(abs(t[0])), "fu": fu, "pm": pm}


def step_drive(amplitude: float, t_step: float = 1e-9, t_rise: float = 100e-12, period: float = 1.5e-8) -> str:
    """A differential input step of `amplitude` (V) at `t_step`, with a rise time `t_rise`."""
    return f"PULSE(0 {amplitude:g} {t_step:g} {t_rise:g} {t_rise:g} {period:g} {2 * period:g})"


def simulate_step(name: str, d: dict, step: str = STEP, t_stop: float = 15e-9, t_step: float = 5e-12) -> dict:
    """Transient response of the plain network to a differential input step: time, differential output (outa - outb;
    positive for a positive input step, the half circuit of outa follows its gate) and the common-mode drift."""
    deck = ["* two-stage OTA: step response", *circuit(d, drive=step), ".options reltol=1e-5 vntol=1e-9 abstol=1e-13",
            ".control", "op", f"tran {t_step:g} {t_stop:g} 0 {t_step:g}", "let vod = v(outa) - v(outb)", "let vcm = (v(outa) + v(outb)) / 2",
            f"write {name}.raw vod vcm v(outa) v(outb) v(o1a) v(o1b)", ".endc", ".end"]
    raw = spice.run(name, deck).raw(f"{name}.raw")
    return {"t": raw["time"].real, "vod": raw["vod"].real, "vcm": raw["vcm"].real, "outa": raw["v(outa)"].real,
            "outb": raw["v(outb)"].real, "o1a": raw["v(o1a)"].real}


def simulate_noise(name: str, d: dict, points: int = 40, fstart: float = 1e3, fstop: float = 1e11) -> dict:
    """Differential output noise (V/sqrt(Hz)) of the plain network, flicker noise included; the gate bias and
    common-mode loop resistors are noiseless. Returns the frequency vector and the spectrum."""
    deck = ["* two-stage OTA: noise", *circuit(d, drive="DC 0 AC 1"), ".control", "op",
            f"noise v(outa,outb) VSD dec {points} {fstart:g} {fstop:g}", "setplot noise1", f"write {name}.raw onoise_spectrum", ".endc", ".end"]
    raw = spice.run(name, deck).raw(f"{name}.raw")
    return {"f": raw["frequency"].real, "onoise": raw["onoise_spectrum"].real}


# --- the book's closed-form predictions and a small-signal model of the sized circuit ------------------------------------


def book_equations(d: dict, vals: dict | None = None, printed_670: bool = False) -> dict:
    """What the book's equations say about the sized design (6.60 - 6.70), from the lookups of every device at its
    bias: low-frequency loop gain, unity-gain frequency (6.67), non-dominant poles (6.68), (6.69), the phase margin of
    the three-pole loop, the first-order settling time of (6.11) at the unity-gain frequency and the integrated
    differential output noise of (6.70)."""
    vals = vals or device_values(d)
    spec = d["spec"]
    v1, v2, v3, v4 = (vals[r] for r in ROLES)
    beta, CC, C1, CLtot = d["beta"], d["Cc"], d["point"]["C1"] * d["scale"], d["CLtot"]
    gm1, gm2 = v1["gm"], v2["gm"]
    R1, R2 = 1 / (v1["gds"] + v3["gds"]), 1 / (v2["gds"] + v4["gds"])
    a1, a2 = gm1 * R1, gm2 * R2
    L0 = beta * a1 * a2
    wu1 = beta * a1 * a2 / (R1 * (C1 + CC * (1 + a2)) + R2 * (CLtot + CC))
    wp2 = gm2 / (C1 + C1 * CLtot / CC + CLtot)
    wp3 = gm2 / C1
    fu1, fp2, fp3 = wu1 / (2 * math.pi), wp2 / (2 * math.pi), wp3 / (2 * math.pi)
    pm = 90 - math.degrees(math.atan(fu1 / fp2)) - math.degrees(math.atan(fu1 / fp3))
    kT = KB * d["cfg"].device("M1").TEMP
    g1, g2, g3, g4 = (vals[r]["gamma"] for r in ROLES)
    noise2 = 2 * kT / (beta * CC) * g1 * (1 + g3 * v3["gm"] / (g1 * gm1)) + 2 * kT / CLtot * ((1 if printed_670 else 0) + g2 * (1 + g4 * v4["gm"] / (g2 * gm2)))
    return {"L0": L0, "gm1R1": a1, "gm2R2": a2, "fu1": fu1, "fp2": fp2, "fp3": fp3, "pm": pm, "ts": math.log(1 / spec.ed) / (2 * math.pi * fu1),
            "vn": math.sqrt(noise2), "C1": C1}


class SmallSignal:
    """The half circuit of the OTA in differential mode as a linear network: first-stage output node o1 (conductance
    G1 = gds1 + gds3, capacitance C1), output node (G2 = gds2 + gds4, capacitance Cout without the Miller capacitors),
    the Miller capacitance Cgd2 directly and CCadd in series with RZ between them, and the feedback network as a
    capacitive divider (feedback factor beta, input coupling kin: the gate of M1 sits at kin v_s - beta v_out).
    Noise: S1 and S2 are the thermal current noise densities (A^2/Hz) of the devices of stage 1 (M1, M3) and stage 2
    (M2, M4), S1fl and S2fl their flicker densities at 1 Hz. Arguments in SI units (S, F, ohm); the polynomials are
    in p = s / 1e9 with conductances in mS and capacitances in pF, which keeps their coefficients near one."""

    SCALE = 1e9

    def __init__(self, *, gm1, gm2, G1, G2, C1, Cout, Cgd2, CCadd, RZ, beta, kin, S1, S2, S1fl=0.0, S2fl=0.0, Svz=0.0):
        mS, pF = 1e-3, 1e-12
        self.beta, self.kin = beta, kin
        self.gm1, self.gm2, self.G1, self.G2 = gm1 / mS, gm2 / mS, G1 / mS, G2 / mS
        self.C1, self.Cout, self.Cgd2, self.CCadd = C1 / pF, Cout / pF, Cgd2 / pF, CCadd / pF
        self.RZ = RZ * mS  # kOhm
        self.S1, self.S2, self.S1fl, self.S2fl, self.Svz = S1, S2, S1fl, S2fl, Svz  # Svz: thermal voltage noise (V^2/Hz) of RZ
        P = np.polynomial.Polynomial
        a = self.RZ * self.CCadd
        D = P([1.0, a]).trim()
        s = P([0.0, 1.0])
        Ym = s * (self.Cgd2 + self.CCadd) + s * s * (a * self.Cgd2)  # the admittance of the Miller network times D
        self.D = D
        self.A11 = (self.G1 + s * self.C1) * D + Ym
        self.A21 = self.gm2 * D - Ym
        self.A22 = (self.G2 + s * self.Cout) * D + Ym
        self.A12 = -(Ym + self.gm1 * self.beta * D)
        self.det = (self.A11 * self.A22 - self.A12 * self.A21).trim()
        self.det_open = (self.A11 * self.A22 + Ym * self.A21).trim()  # the loop open at the gate of M1

    @classmethod
    def of_design(cls, d: dict, vals: dict | None = None):
        """The network of a sized design (`size`) from the lookups of every device at its bias (`device_values`):
        the neutralization capacitor Cn loads the first-stage output once, and replaces the Miller effect of Cgd1
        by one more Cgd1 at the input (Cin = Cgg1 + Cn)."""
        vals = vals or device_values(d)
        v1, v2, v3, v4 = (vals[r] for r in ROLES)
        T = d["cfg"].device("M1").TEMP
        Cn, CF, CS = d["Cn"], d["CF"], d["CS"]
        cin = v1["cgg"] + Cn
        beta = CF / (CF + CS + cin)
        return cls(gm1=v1["gm"], gm2=v2["gm"], G1=v1["gds"] + v3["gds"], G2=v2["gds"] + v4["gds"],
                   C1=v2["cgs"] + v1["cdd"] + v3["cdd"] + Cn,
                   Cout=d["CL"] + (1 - beta) * CF + (v2["cdd"] - v2["cgd"]) + v4["cdd"],
                   Cgd2=v2["cgd"], CCadd=d["CCadd"], RZ=d["RZ"], beta=beta, kin=CS / (CF + CS + cin),
                   S1=4 * KB * T * (v1["gamma"] * v1["gm"] + v3["gamma"] * v3["gm"]),
                   S2=4 * KB * T * (v2["gamma"] * v2["gm"] + v4["gamma"] * v4["gm"]),
                   S1fl=v1["sfl"] + v3["sfl"], S2fl=v2["sfl"] + v4["sfl"], Svz=4 * KB * T * d["RZ"])

    def _eval(self, poly, f):
        return poly(2j * np.pi * np.asarray(f) / self.SCALE)

    def loop(self, f):
        """Loop gain T(f) (the return ratio at the gate of M1)."""
        return self.beta * self.gm1 * self._eval(self.D * self.A21, f) / self._eval(self.det_open, f)

    def closed_loop(self, f):
        """Differential output over differential input of the network (about G at low frequency)."""
        return self.kin * self.gm1 * self._eval(self.D * self.A21, f) / self._eval(self.det, f)

    def loop_poles(self):
        """Poles (Hz, ascending) of the loop gain, without the pole that the zero of the RZ CCadd network cancels."""
        poles, zeros = self.det_open.roots(), (self.D * self.A21).roots()
        kept = [x for x in poles if not any(abs(x - z) < 1e-6 * abs(x) for z in zeros)]
        return sorted(abs(x) * self.SCALE / (2 * math.pi) for x in kept)

    def noise_density(self, f, flicker: bool = False, rz: bool = True):
        """Differential output noise density (V/sqrt(Hz)) of the channel noise of the four devices (thermal, and with
        `flicker` the 1/f noise as well) and, with `rz`, of the two resistors RZ, which sit in series with CCadd.
        Two half circuits: twice the power of one."""
        f = np.asarray(f, dtype=float)
        den = self._eval(self.det, f)
        h1 = np.abs(self._eval(self.A21 * self.D, f) / den) * 1e3  # first-stage noise current to the output, ohm
        h2 = np.abs(self._eval(self.A11 * self.D, f) / den) * 1e3  # second-stage noise current to the output
        h3 = np.abs(self._eval((self.A11 + self.A21) * np.polynomial.Polynomial([0.0, self.CCadd]), f) / den)  # RZ's voltage noise
        s1 = self.S1 + (self.S1fl / f if flicker else 0.0)
        s2 = self.S2 + (self.S2fl / f if flicker else 0.0)
        return np.sqrt(2 * (h1**2 * s1 + h2**2 * s2 + (h3**2 * self.Svz if rz else 0.0)))

    def step(self, t_ns, amplitude: float = 10e-3):
        """Differential output (V) for a differential input step of `amplitude` at t = 0 (t in ns)."""
        num = np.polynomial.Polynomial(self.kin * self.gm1 * amplitude * (self.D * self.A21).coef).trim()
        system = signal.lti(num.coef[::-1], self.det.coef[::-1])
        _, y = signal.step(system, T=np.asarray(t_ns))
        return y


def noise_integral(f, density, fmin: float = 1e6):
    """rms (V) of a noise density over the points of `f` at and above `fmin`."""
    return float(fc.integrate_noise(f, density, fmin)[1][-1])


NOISE_FREQ = np.logspace(6, 11, 501)  # Hz: the integration band of the noise (the book's Figure 6.32 runs from 1 MHz to 100 GHz)


def noise_estimate(d: dict, vals: dict | None = None) -> float:
    """Integrated differential output noise (V rms, 1 MHz to 100 GHz) that the small-signal model of the sized design
    gives with the flicker noise of the tables and the thermal noise of the resistors RZ in it."""
    ss = SmallSignal.of_design(d, vals)
    return noise_integral(NOISE_FREQ, ss.noise_density(NOISE_FREQ, flicker=True), NOISE_FREQ[0])


def noise_scale(d: dict, vals: dict | None = None) -> float:
    """The factor by which all currents, widths and capacitances of the design must grow for the noise to meet the
    specification: the noise power falls as one over the factor (Section 6.1.2)."""
    return (noise_estimate(d, vals) / d["spec"].vod_noise) ** 2


def noise_corrected_current(opt: dict) -> float:
    """ID1 + ID2 (A) of the design `opt` once it is scaled to meet the noise specification with the flicker noise
    included: the score that ranks the candidates (the sweep itself uses the thermal noise of (6.70))."""
    d = size(opt["cfg"], opt["spec"], opt, corner=opt["corner"], temperature=opt["temperature"])
    return opt["point"]["ID"] * noise_scale(d)


# --- the book's own design (65 nm), for comparison -----------------------------------------------------------------------

BOOK = {
    "table_6_7": {"rho": 0.3, "beta_rel": 0.81, "ratio": 0.53, "rself1": 0.40, "rself2": 0.28, "gm_id1": 15.2, "gm_id2": 20.6,
                  "CS": 198e-15, "CC": 416e-15, "ID1": 157e-6, "ID2": 196e-6},
    "first_sweep": {"ID": 318e-6, "beta_rel": 0.84, "ratio": 0.56, "ID1": 134e-6, "ID2": 184e-6, "gm_id1": 16.9, "gm_id2": 24.2,
                    "rself1": 0.29, "rself2": 0.40, "rho": 0.5},
    "iterated": {"ID": 387e-6, "rself1": 0.18, "rself2": 0.53},
    "figure_6_29": {"M1": (48.4e-6, 0.15e-6), "M2": (120.3e-6, 0.2e-6), "M3": (32.3e-6, 0.2e-6), "M4": (22.1e-6, 0.15e-6),
                    "Cn": 17e-15, "CCadd": 375e-15, "Cgd2": 41.7e-15, "RZ": 247.0},
    "spice": {"L0": 93.0, "fu": 203.37e6, "pm": 79.64, "ts": 4.24e-9, "vod_final": 19.79e-3, "noise": 436.8e-6},
}


def book_noise_forms(gmR: float = 18.6, gamma: float = 0.8, T: float = 300.0) -> dict:
    """The integrated differential output noise (V rms) of the book's own design (`BOOK["table_6_7"]`, all
    gm/gds products equal to `gmR`, gamma = 0.8 everywhere, gm3 = gm1, gm4 = gm2/2, no RZ and Cgd2 in the model)
    by (6.70) as printed, (6.70) without the 1 + in its second term, and by integrating the noise of the linear
    network of `SmallSignal` over frequency. The book's Table 6.7 is consistent with the second form (its CC gives
    400 uV); the exact value is above it, the printed form far above."""
    b = BOOK["table_6_7"]
    beta = b["beta_rel"] / 3
    Cc = b["CC"]
    CLtot = b["ratio"] * Cc
    C1 = b["rho"] * Cc * (1 + b["rself1"])
    gm1, gm2 = b["gm_id1"] * b["ID1"], b["gm_id2"] * b["ID2"]
    gm3, gm4 = gm1, 0.5 * gm2
    kT = KB * T
    t1 = 2 * kT / (beta * Cc) * gamma * (1 + gm3 / gm1)
    t2 = 2 * kT / CLtot * gamma * (1 + gm4 / gm2)
    ss = SmallSignal(gm1=gm1, gm2=gm2, G1=gm1 / gmR, G2=gm2 / gmR, C1=C1, Cout=CLtot, Cgd2=0.0, CCadd=Cc, RZ=0.0, beta=beta,
                     kin=0.0, S1=4 * kT * gamma * (gm1 + gm3), S2=4 * kT * gamma * (gm2 + gm4))
    f = np.logspace(3, 12, 4000)
    return {"without_one": math.sqrt(t1 + t2), "printed": math.sqrt(t1 + t2 + 2 * kT / CLtot), "exact": noise_integral(f, ss.noise_density(f), 1e3),
            "Cc_without_one": Cc * math.sqrt(t1 + t2) ** 2 / 400e-6**2, "Cc_printed": Cc * (t1 + t2 + 2 * kT / CLtot) / 400e-6**2}
