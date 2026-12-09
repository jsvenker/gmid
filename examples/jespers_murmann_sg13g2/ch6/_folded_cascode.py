"""The folded-cascode OTA of Section 6.2 (Examples 6.4, 6.5 and 6.6) on IHP SG13G2.

Equations of the book (section 6.2, p. 341-363), with the errata that concern them:

    (6.38)  wp2  = (gm3 + gmb3) / (Cdd1 + Css3 + Cdd2)             non-dominant pole, at the fold node
    (6.42)  wu1  = beta kappa gm1 / CLtot                           unity-gain frequency of the loop
    (6.43)  kappa = (gm3 + gmb3) / (gm3 + gmb3 + gds1 + gds2)       current division at the fold node
    (6.44)  CLtot = [CL + (1 - beta) CF] (1 + rself)                total load, rself the self-loading
    (6.45)  rself = (Cdd3 + Cdd4) / (CL + (1 - beta) CF)
    (6.46)  beta  = CF / (CF + CS + Cin)                            feedback factor
    (6.47)  Cin   = Cgg1 + Cgd1 gm1/gm3                             input capacitance
    (6.50)  L0    = beta kappa gm1 Ro,   (6.51) 1/Ro = gds4/(1 + gm4/gds5) + gds3/(1 + gm3/(gds1 + gds2))
    (6.52)  1/L0  = 1/(beta kappa) [1/((1 + gm5/gds5) gm4/gds4) + 1/((1 + gm2/(3 gds2)) gm3/gds3)]
    (6.53)  vod^2 = alpha kT / (beta CLtot),  (6.54) alpha = 2 (gamma1 + gamma5 g5/g1 + 2 gamma2 g2/g1), g = gm/ID
    (6.55)-(6.59) slewing (Section 6.2.3), with the corrected (6.58):
            wu1 = (X - 1 + ln(1/(ed X))) / ts,  X = vOD,final (beta/2) (gm/ID)1

The folded cascode of Figure 6.15 has the input pair M1a,b, the current sources M2a,b of the folded
branch (2 ID1), the cascodes M3a,b (ID1) and, on the other side of the output, the cascodes M4a,b and
the current sources M5a,b (ID1 each). `Config` names the polarities the topology allows:

    p-input  M1 p-channel (the book's circuit), M2 and M3 n-channel, M4 and M5 p-channel
    n-input  M1 n-channel, M2 and M3 p-channel, M4 and M5 n-channel

Operating points (the supply and the differential peak-to-peak output swing are specifications: each half
circuit swings symmetrically around VDD/2, and what is left below and above the swing is shared equally by
the two devices of each stack, `Config.v_cas` each; 0.2 V for 1.2 V and 0.8 V):

    M2, M5   VDS = v_cas,  VSB = 0       (source at the rail)
    M3, M4   VDS = VDD/2 - v_cas,  VSB = v_cas   (output at VDD/2; the bulks of M2, M3 are at their rail,
                                          those of M4, M5 at the other one, as in Figure 6.15)
    M1       VDS = VDD - 2 v_cas  (tail source v_cas from its rail, fold node v_cas from the other one);
                           p-channel: bulk at the source; n-channel: bulk at VSS, VSB = v_cas.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy import signal

from bookkit import spice, tech

KB = tech.kB
ROLES = ("M2", "M3", "M4", "M5")
ALL_ROLES = ("M1", *ROLES)
BOOK_KAPPA = 0.7  # the book's conservative current-division factor for the first pass of Example 6.4 (an intrinsic gain of about 10)
FIRST_PASS_BETA = 0.75  # and its first-order feedback factor, as a fraction of beta_max
FIRST_PASS_GM_ID1 = 20.0  # S/A: the inversion level of the input pair that the first pass assumes for kappa


@dataclasses.dataclass(frozen=True)
class Config:
    """One polarity of the topology in one voltage class, with the table devices of each group:
    m1 the input pair, m23 the current sources and cascodes of the fold (M2, M3), m45 those on the
    other side of the output (M4, M5). The devices may be standard or RF variants. `m2`..`m5` give a
    device of its own to one role (a flavour of the group's polarity), which the group's device
    otherwise provides."""

    name: str  # "p-input", "n-input"
    m1: str  # device names of tech.DEVICES
    m23: str
    m45: str
    swing_pp: float = 0.8  # differential peak-to-peak output swing the stacks must leave room for, V
    m2: str | None = None
    m3: str | None = None
    m4: str | None = None
    m5: str | None = None

    @property
    def vdd(self) -> float:
        return tech.FAMILIES[tech.DEVICES[self.m1][0]][1]

    @property
    def v_out(self) -> float:
        """Output common mode."""
        return self.vdd / 2

    @property
    def v_cas(self) -> float:
        """VDS of M2 and M5 (and the headroom of M3 and M4 above them) at the end of the output swing."""
        return round(self.vdd / 4 - self.swing_pp / 8, 9)

    def bias(self, role: str) -> tuple[float, float]:
        """(VDS, VSB) of a device of Figure 6.15 at the output common mode."""
        return {
            "M1": (self.vdd - 2 * self.v_cas, self.vsb1),
            "M2": (self.v_cas, 0.0),
            "M3": (self.v_out - self.v_cas, self.v_cas),
            "M4": (self.vdd - self.v_out - self.v_cas, self.v_cas),
            "M5": (self.v_cas, 0.0),
        }[role]

    @property
    def n_input(self) -> bool:
        return self.m1.endswith("nmos")

    @property
    def vsb1(self) -> float:
        """Source-bulk voltage of the input pair: its bulk is at the source when p-channel (own well)
        and at VSS, the tail node `v_cas` above, when n-channel (the substrate)."""
        return self.v_cas if self.n_input else 0.0

    @property
    def flavours(self) -> dict:
        """The table device of each role of Figure 6.15."""
        return {"M1": self.m1, "M2": self.m2 or self.m23, "M3": self.m3 or self.m23, "M4": self.m4 or self.m45,
                "M5": self.m5 or self.m45}

    @property
    def label(self) -> str:
        """The devices in a few words: 'n-input: lv_nmos / lv_pmos / lv_nmos' (M1 / M2, M3 / M4, M5), or one
        entry per role when M2 and M3, or M4 and M5, differ."""
        short = lambda name: name.removeprefix("sg13_")
        f = self.flavours
        if f["M2"] == f["M3"] and f["M4"] == f["M5"]:
            return f"{self.name}: {short(f['M1'])} / {short(f['M2'])} / {short(f['M4'])}"
        return f"{self.name}: " + ", ".join(f"{role} {short(name)}" for role, name in f.items())

    def rf(self, *roles: str) -> "Config":
        """The configuration with the RF variant of the devices of these roles (all five when none is named)."""
        changes = {}
        for role in roles or ALL_ROLES:
            name = self.flavours[role]
            family = "hv" if "_hv_" in name else "lv"
            changes["m" + role[1]] = f"sg13_{family}_rf_{'nmos' if name.endswith('nmos') else 'pmos'}"
        return dataclasses.replace(self, **changes)

    def device(self, role: str, corner: str = "tt", temperature: int = 27):
        return tech.device(self.flavours[role], corner, temperature)

    def look(self, role: str, out: str, corner: str = "tt", temperature: int = 27, **at):
        """Lookup of `out` for the device of `role` at its bias, by GM_ID (or ID_W...) and L."""
        vds, vsb = self.bias(role)
        return self.device(role, corner, temperature).lookup(out, VDS=vds, VSB=vsb, **at)

    def vgs(self, role: str, corner: str = "tt", temperature: int = 27, **at):
        vds, vsb = self.bias(role)
        return self.device(role, corner, temperature).lookup_vgs(VDS=vds, VSB=vsb, **at)


def configs(family: str = "lv", rf: bool = True) -> list[Config]:
    """Every combination of polarity and device flavour (standard or RF variant) of the three groups
    that the topology allows in one voltage class: 8 per polarity with RF variants, 2 without."""
    tag = "hv" if family == "hv" else "lv"
    flavours = ("", "rf_") if rf else ("",)
    out = []
    for first, second, name in (("n", "p", "n-input"), ("p", "n", "p-input")):
        for f1 in flavours:
            for f23 in flavours:
                for f45 in flavours:
                    out.append(Config(name, f"sg13_{tag}_{f1}{first}mos", f"sg13_{tag}_{f23}{second}mos",
                                      f"sg13_{tag}_{f45}{first}mos"))
    return out


@dataclasses.dataclass(frozen=True)
class Spec:
    """Specifications of Example 6.5 (and of 6.4: swing and L0 > 50)."""

    ts: float = 5e-9  # settling time
    ed: float = 1e-3  # dynamic settling error
    vod_noise: float = 400e-6  # integrated differential output noise, V rms
    FO: float = 0.5  # fan-out CL/CS
    G: float = 2.0  # closed-loop gain CS/CF
    L0_min: float = 50.0
    ratio_min: float = 4.0  # wp2/wu1 of the critically damped loop (Table 6.4), the book's requirement
    gm_id_cas: float = 15.0  # inversion level of M2 to M5 (Example 6.4)
    gamma: float | None = None  # thermal noise factor of every transistor: None takes it from the tables
    #                             (STH/(4 k T gm) at each bias), 0.7 is the book's value for its 65 nm models
    T: float = 300.15  # K, the tables' 27 C
    vod_step: float | None = None  # differential output step the loop must slew through (Section 6.2.3), V;
    #                                None: small-signal (linear) settling only, (6.11)

    @property
    def fu1(self) -> float:
        """(6.11), (6.12): first-order estimate of the loop's unity-gain frequency, Hz."""
        return math.log(1 / self.ed) / (2 * math.pi * self.ts)

    @property
    def beta_max(self) -> float:
        return 1 / (1 + self.G)

    def wu1_required(self, beta, gm_id1):
        """Unity-gain frequency (rad/s) the loop needs for the settling time: (6.11) for small signals,
        the corrected (6.58) with X of (6.59) when the output must slew through `vod_step`."""
        if self.vod_step is None:
            return np.full(np.broadcast(beta, gm_id1).shape, math.log(1 / self.ed) / self.ts)
        X = np.maximum(self.vod_step * np.asarray(beta) / 2 * np.asarray(gm_id1), 1.0)
        return (X - 1 + np.log(1 / (self.ed * X))) / self.ts


def stack(s: Spec, L23: float, L45: float):
    """The (gm/ID, L) dictionaries of M2 to M5 for the book's choices: one inversion level for all four
    devices (`Spec.gm_id_cas`), one length for the pair M2, M3 and one for M4, M5."""
    return ({r: s.gm_id_cas for r in ROLES}, {"M2": L23, "M3": L23, "M4": L45, "M5": L45})


def gamma_of(s: Spec, value):
    """Thermal noise factor to use: the spec's (the book's 0.7) or the one the tables give."""
    return value if s.gamma is None else s.gamma


# --- the output branch: Example 6.4 -----------------------------------------------------------------


def branch(cfg: Config, role: str, gm_id, L, corner: str = "tt", temperature: int = 27) -> dict:
    """What the sizing needs of one device of the output branch at its bias, by gm/ID and L."""
    at = dict(GM_ID=gm_id, L=L)
    look = lambda out: cfg.look(role, out, corner, temperature, **at)
    wt = look("GM_CGG")
    return {
        "gm_gds": look("GM_GDS"),
        "jd": look("ID_W"),
        "cdd_w": look("CDD_W"),
        "css_w": look("CSS_W"),
        "cdd_gm": look("CDD_GM"),
        "gmb_gm": look("GMB_GM"),
        "wt": wt,  # transit frequency (rad/s), total gate capacitance
        "fT": wt / (2 * math.pi),
        "vgs": cfg.vgs(role, corner, temperature, **at),
        "vdsat": look("VDSAT"),
        "gamma": look("STH_GM") / (4 * KB * cfg.device(role, corner, temperature).TEMP),
    }


def loop_gain_652(g2, g3, g4, g5, beta, kappa):
    """(6.52); g_i = gm/gds of M_i."""
    return beta * kappa / (1 / ((1 + g5) * g4) + 1 / ((1 + g2 / 3) * g3))


def fp2_638(gm_id3, b2: dict, b3: dict, cdd1_over_cdd2=1.0):
    """(6.38) per unit current ID1 (the pole does not depend on it): gm3 + gmb3 over Cdd1 + Css3 + Cdd2,
    with Cdd1 = Cdd2 (the book's assumption: it lets the pole be estimated before M1 is sized);
    M2 carries 2 ID1. Hz."""
    gm = gm_id3 * (1 + b3["gmb_gm"])
    css3 = b3["css_w"] / b3["jd"]
    cdd2 = 2 * b2["cdd_w"] / b2["jd"]
    return gm / (css3 + (1 + cdd1_over_cdd2) * cdd2) / (2 * math.pi)


def first_pass_kappa(cfg: Config, s: Spec, L23, L1: float, gm_id1: float = FIRST_PASS_GM_ID1):
    """The current-division factor (6.43), last line, before M1 is sized. The book assumes 0.7 (it reasons from an
    intrinsic gain of about 10 in its 65 nm process); here it follows from the same reasoning with this
    configuration's own tables: M1 at inversion level `gm_id1` and length L1, M2 at the stack's inversion level and
    the length(s) L23."""
    g1 = cfg.look("M1", "GM_GDS", GM_ID=gm_id1, L=L1)
    g2 = cfg.look("M2", "GM_GDS", GM_ID=s.gm_id_cas, L=np.asarray(L23, dtype=float))
    return 1 / (1 + gm_id1 / s.gm_id_cas / g1 + 2 / g2)


def pole_ratio_metrics(ratio):
    """Table 6.4 from wp2/wu1: Q, wu/wu1 and the phase margin in degrees (the two-pole loop)."""
    r = np.asarray(ratio, dtype=float)
    x = np.sqrt(r**2 * (-1 + np.sqrt(1 + 4 / r**2)) / 2)
    return 1 / np.sqrt(r), x, 90 - np.degrees(np.arctan(x / r))


def step_two_pole(ratio: float, t):
    """Closed-loop step response (0 to 1) of the two-pole loop of (6.39), (6.40),
    1/(1 + s tau + s^2 tau^2/ratio), with t in units of tau = 1/wu1 and ratio = wp2/wu1."""
    _, y = signal.step(signal.lti([1.0], [1.0 / ratio, 1.0, 1.0]), T=np.asarray(t, dtype=float))
    return y


def settling_two_pole(ratio: float, ed: float, points: int = 20000):
    """Settling time of the closed loop with the second pole at wp2 = ratio wu1 (Section 6.2.1):
    ts/tau, the time after which the step response stays within ed of its final value."""
    t = np.linspace(0, 40.0, points)
    y = step_two_pole(ratio, t)
    outside = np.nonzero(np.abs(1 - y) > ed)[0]
    return float(t[outside[-1] + 1]) if len(outside) else 0.0


# --- the input pair and the two-dimensional search: Example 6.5 --------------------------------------


def input_pair(cfg: Config, L1, gm_id1, corner: str = "tt", temperature: int = 27) -> dict:
    """Lookups of M1 along a gm/ID vector: transit frequency, Cgd/Cgg, gm/gds, current density, gamma."""
    at = dict(GM_ID=gm_id1, L=L1)
    look = lambda out: cfg.look("M1", out, corner, temperature, **at)
    return {
        "gm_gds": look("GM_GDS"), "wt": look("GM_CGG"), "cgd_cgg": look("CGD_CGG"), "jd": look("ID_W"),
        "gamma": look("STH_GM") / (4 * KB * cfg.device("M1", corner, temperature).TEMP),
    }


def noise_factor(s: Spec, gm_id1, gamma1, gamma2, gamma5, gm_id2, gm_id5):
    """alpha of (6.54): 2 (gamma1 + gamma5 g5/g1 + 2 gamma2 g2/g1), g = gm/ID; the book's gamma of
    the spec when it gives one."""
    gamma1, gamma2, gamma5 = (gamma_of(s, g) for g in (gamma1, gamma2, gamma5))
    return 2 * (gamma1 + gamma5 * gm_id5 / gm_id1 + 2 * gamma2 * gm_id2 / gm_id1)


def design_curve(s: Spec, gm_id1, in1: dict, gm_id_cas: dict, b2: dict, b5: dict, cself: float = 0.0):
    """The self-consistent design points of Example 6.5 along the gm/ID vector of M1 (small-signal settling).

    The book sweeps beta and looks, for each beta_k, for the gm/ID where the actual beta (6.46)
    equals it. The actual beta follows from the noise (CLtot, 6.53), the bandwidth (gm1, 6.42) and
    the input pair's transit frequency (Cin, 6.47); with beta = CF/(CF + CS + Cin) the condition is
    a quadratic in beta for each gm/ID:

        cself (1 + G) beta^2 - [A (1 + G) + cself - B] beta + [A - B (FO G + 1)] = 0,
        A = alpha kT / vn^2,  B = (1 + Cgd/Cgg gm1/gm3) wu1 A / (kappa wT1),

    with CLtot = A/beta and CF = (CLtot - cself)/(FO G + 1 - beta). The smaller root is the one that
    continues the solution for cself = 0; the larger one has CF < 0. `design_curve_sweep` does it as
    the book does, for comparison. Returns arrays along gm/ID1 (NaN where there is no solution).
    """
    gm_id1 = np.asarray(gm_id1, dtype=float)
    wu1 = 2 * math.pi * s.fu1
    gm_id3 = gm_id_cas["M3"]
    alpha = noise_factor(s, gm_id1, in1["gamma"], b2["gamma"], b5["gamma"], gm_id_cas["M2"], gm_id_cas["M5"])
    A = alpha * KB * s.T / s.vod_noise**2
    kappa = 1 / (1 + (1 / in1["gm_gds"]) * gm_id1 / gm_id3 + 2 / b2["gm_gds"])  # (6.43), last line
    c = 1 + in1["cgd_cgg"] * gm_id1 / gm_id3
    B = c * wu1 * A / (kappa * in1["wt"])
    a2 = cself * (1 + s.G)
    a1 = -(A * (1 + s.G) + cself - B)
    a0 = A - B * (s.FO * s.G + 1)
    disc = a1**2 - 4 * a2 * a0
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = 2 * a0 / (-a1 + np.sqrt(disc))
    valid = np.isfinite(beta) & (beta >= 0.2 * s.beta_max) & (beta <= s.beta_max * (1 + 1e-9))  # the book sweeps 0.2 to 1 beta_max
    beta = np.where(valid, beta, np.nan)
    cltot = A / beta
    CF = (cltot - cself) / (s.FO * s.G + 1 - beta)
    valid &= CF > 0
    beta, cltot, CF = (np.where(valid, x, np.nan) for x in (beta, cltot, CF))
    gm1 = wu1 * cltot / (beta * kappa)
    ID1 = gm1 / gm_id1
    Cgg1 = gm1 / in1["wt"]
    return {
        "gm_id1": gm_id1, "beta": beta, "cltot": cltot, "CF": CF, "kappa": kappa, "gm1": gm1, "ID1": ID1,
        "Cgg1": Cgg1, "Cin": Cgg1 * c, "alpha": alpha, "fT1": in1["wt"] / (2 * math.pi),
        "wu1": np.full(gm_id1.shape, wu1),
    }


def design_curve_sweep(s: Spec, gm_id1, in1: dict, gm_id_cas: dict, b2: dict, b5: dict, cself=0.0, betas=None):
    """The same points as `design_curve`, found as the book does: a for-loop over beta_k with a
    vector of gm/ID, and the entry of the vector where the actual beta is nearest to beta_k. The
    required unity-gain frequency may depend on beta and gm/ID (`Spec.wu1_required`: slewing).
    Returns (gm/ID1, ID1, beta_k) of the matched points, NaN where beta_k is outside the vector's range."""
    gm_id1 = np.asarray(gm_id1, dtype=float)
    if betas is None:
        betas = s.beta_max * np.arange(0.2, 1.0005, 0.001)
    gm_id3 = gm_id_cas["M3"]
    alpha = noise_factor(s, gm_id1, in1["gamma"], b2["gamma"], b5["gamma"], gm_id_cas["M2"], gm_id_cas["M5"])
    kappa = 1 / (1 + (1 / in1["gm_gds"]) * gm_id1 / gm_id3 + 2 / b2["gm_gds"])
    out_gm_id = np.full(len(betas), np.nan)
    out_id = np.full(len(betas), np.nan)
    for j, beta in enumerate(betas):
        cltot = alpha / beta * KB * s.T / s.vod_noise**2
        CF = (cltot - cself) / (s.FO * s.G + 1 - beta)
        CS = s.G * CF
        gm1 = s.wu1_required(beta, gm_id1) * cltot / beta / kappa
        cin = gm1 / in1["wt"] * (1 + in1["cgd_cgg"] * gm_id1 / gm_id3)
        beta_actual = CF / (CF + CS + cin)
        if not np.isfinite(beta_actual).any() or not (np.nanmin(beta_actual) <= beta <= np.nanmax(beta_actual)):
            continue  # no match inside the vector (the book's interp1 returns 0)
        m = int(np.nanargmin(np.abs(beta_actual - beta)))
        out_gm_id[j], out_id[j] = gm_id1[m], gm1[m] / gm_id1[m]
    return out_gm_id, out_id, np.asarray(betas)


def interior_minimum(values):
    """Index of the minimum of a curve that has NaN where there is no design, or None when the
    minimum is at an end of the finite stretch (a monotonic curve has no optimum)."""
    finite = np.nonzero(np.isfinite(values))[0]
    if len(finite) < 3:
        return None
    m = int(finite[np.argmin(values[finite])])
    return None if m in (finite[0], finite[-1]) else m


def edge_current(cfg: Config, s: Spec, pick: dict, L1: float | None = None) -> float:
    """The least current among the self-consistent designs of the input pair (no self-loading), at its shortest
    length unless L1 is given, for the stack of `pick` (a result of `pick_lengths`). Where the curve has no interior
    minimum (`interior_minimum` is None) this is the current at the end of the range of inversion levels that have
    designs: the design there is the best that exists, not an optimum of the kind the book looks for."""
    g = np.arange(5, 27.0001, 0.05)
    gm_id_cas, Lcas = stack(s, pick["L23"], pick["L45"])
    b = {r: branch(cfg, r, s.gm_id_cas, Lcas[r]) for r in ROLES}
    in1 = input_pair(cfg, float(cfg.device("M1").L[0]) if L1 is None else L1, g)
    return float(np.nanmin(design_curve(s, g, in1, gm_id_cas, b["M2"], b["M5"], 0.0)["ID1"]))


def optimize(cfg: Config, s: Spec, L1: float, gm_id_cas: dict, Lcas: dict, gm_id1=None, iterations: int = 8,
             corner: str = "tt", temperature: int = 27) -> dict:
    """Example 6.5 for one input length: the minimum-current point of the design curve and the
    self-loading iteration (Section 3.1.7): start with cself = 0, take the minimum of ID1 along
    the curve, compute the self-loading Cdd3 + Cdd4 at that current and repeat.

    Returns a dict with the final point (`gm_id1`, `ID1`, `beta`, `cltot`, `cself`, `rself`, ...), the
    history of the iteration (`history`: cself, ID1, gm/ID1, beta and CLtot of each pass) and the
    last curve (`curve`); {"feasible": False} where no gm/ID gives a self-consistent point or the
    current has no minimum inside the gm/ID range (it falls monotonically to its end).
    """
    if gm_id1 is None:
        gm_id1 = np.arange(5, 27.0001, 0.01)
    gm_id1 = np.asarray(gm_id1, dtype=float)
    in1 = input_pair(cfg, L1, gm_id1, corner, temperature)
    b = {r: branch(cfg, r, gm_id_cas[r], Lcas[r], corner, temperature) for r in ROLES}
    cself = 0.0
    history = []
    for _ in range(iterations):
        curve = design_curve(s, gm_id1, in1, gm_id_cas, b["M2"], b["M5"], cself)
        m = interior_minimum(curve["ID1"])
        if m is None:
            return {"feasible": False, "history": history, "L1": L1}
        ID1 = float(curve["ID1"][m])
        cself_new = float(ID1 * (gm_id_cas["M3"] * b["M3"]["cdd_gm"] + gm_id_cas["M4"] * b["M4"]["cdd_gm"]))
        history.append({"cself": cself, "ID1": ID1, "gm_id1": float(gm_id1[m]), "beta": float(curve["beta"][m]),
                        "cltot": float(curve["cltot"][m]), "cself_next": cself_new})
        cself = cself_new
    last = history[-1]
    point = {k: float(curve[k][m]) if np.ndim(curve[k]) else float(curve[k]) for k in
             ("gm_id1", "beta", "cltot", "CF", "kappa", "gm1", "ID1", "Cgg1", "Cin", "alpha", "fT1")}
    return {
        "feasible": True, "L1": L1, **point, "cself": last["cself"], "cself_next": last["cself_next"],
        "converged": abs(last["cself_next"] / last["cself"] - 1) < 1e-3,
        "rself": last["cself"] / (point["cltot"] - last["cself"]), "cself_over_cltot": last["cself"] / point["cltot"],
        "history": history, "curve": curve, "gm_id1_axis": gm_id1, "in1": in1, "branch": b,
    }


# --- choosing the lengths of the output branch --------------------------------------------------------


def length_scan(cfg: Config, s: Spec, L23, L45, L1: float, kappa=None, beta_over_max: float = FIRST_PASS_BETA,
                with_current: bool = True) -> dict:
    """Example 6.4 over a grid of lengths, L2 = L3 = L23 and L4 = L5 = L45 as in the book, at the inversion
    level `s.gm_id_cas` of all four devices.

    L0 by (6.52) with the first-pass feedback factor (`beta_over_max` beta_max) and current division `kappa` (default:
    from the tables of the configuration, `first_pass_kappa`; the book's 0.7 is `BOOK_KAPPA`); wp2/wu1 by (6.38)
    (Cdd1 = Cdd2) at the fu1 of the spec; and, where L0 meets its limit (and `with_current`), the lowest current of
    Example 6.5 for an input pair of length L1. Arrays [i, j] run over L23[i], L45[j]; ID1 is NaN where L0 is below
    its limit or there is no design.
    """
    L23, L45 = np.asarray(L23, dtype=float), np.asarray(L45, dtype=float)
    g = s.gm_id_cas
    b2, b3, b4, b5 = (branch(cfg, "M2", g, L23), branch(cfg, "M3", g, L23), branch(cfg, "M4", g, L45),
                      branch(cfg, "M5", g, L45))
    if kappa is None:
        kappa = first_pass_kappa(cfg, s, L23, L1)
    kappa = np.broadcast_to(np.asarray(kappa, dtype=float), L23.shape)
    beta = beta_over_max * s.beta_max
    L0 = loop_gain_652(b2["gm_gds"][:, None], b3["gm_gds"][:, None], b4["gm_gds"][None, :], b5["gm_gds"][None, :],
                       beta, kappa[:, None])
    fp2 = fp2_638(g, b2, b3)
    ratio = fp2 / s.fu1
    ID1 = np.full(L0.shape, np.nan)
    gm_id1 = np.full(L0.shape, np.nan)
    if with_current:
        gm_cas = {r: g for r in ROLES}
        for i, j in zip(*np.nonzero(L0 >= s.L0_min)):
            if ratio[i] < 0.2 * s.ratio_min:
                continue  # no design with a pole this far below the loop's unity-gain frequency
            o = optimize(cfg, s, L1, gm_cas, {"M2": L23[i], "M3": L23[i], "M4": L45[j], "M5": L45[j]},
                         gm_id1=np.arange(5, 27.0001, 0.05), iterations=5)
            if o["feasible"]:
                ID1[i, j], gm_id1[i, j] = o["ID1"], o["gm_id1"]
    return {"L23": L23, "L45": L45, "L0": L0, "fp2": fp2, "ratio": ratio[:, None] * np.ones(L0.shape), "ID1": ID1,
            "gm_id1": gm_id1, "b": {"M2": b2, "M3": b3, "M4": b4, "M5": b5}, "fT3": b3["fT"], "beta": beta,
            "kappa": kappa}


def pick_lengths(scan: dict, s: Spec) -> dict:
    """The pair of `length_scan` the book's requirements leave and the current decides: among the pairs
    with L0 >= L0_min and wp2/wu1 >= ratio_min the lowest ID1. Where no pair has both, the pair with
    the highest wp2/wu1 among those with L0 >= L0_min (what the device can do at best), and where none
    has the L0, the one with the highest L0. `rule` says which."""
    L0, ratio, ID1 = scan["L0"], scan["ratio"], scan["ID1"]
    good = (L0 >= s.L0_min) & (ratio >= s.ratio_min) & np.isfinite(ID1)
    if good.any():
        rule, score = "meets both", np.where(good, -ID1, -np.inf)
    elif (L0 >= s.L0_min).any():
        rule, score = "best pole ratio at the L0 limit", np.where(L0 >= s.L0_min, ratio, -np.inf)
    else:
        rule, score = "highest L0", L0
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)
    return {"i": int(i), "j": int(j), "L23": float(scan["L23"][i]), "L45": float(scan["L45"][j]), "rule": rule,
            "L0": float(L0[i, j]), "fp2": float(scan["fp2"][i]), "ratio": float(ratio[i, j]), "ID1": float(ID1[i, j]),
            "fT3": float(scan["fT3"][i]), "kappa": float(scan["kappa"][i]), "beta": float(scan["beta"]),
            "gm_id1": float(scan["gm_id1"][i, j])}


# --- the sized circuit: Example 6.6 ---------------------------------------------------------------------


def size(cfg: Config, s: Spec, opt: dict, gm_id_cas: dict, Lcas: dict, corner: str = "tt", temperature: int = 27) -> dict:
    """Example 6.6: the widths from the current densities, the capacitors from (6.44).

    `opt` is the final point of `optimize`. Each device is sized at its own bias (VDS, VSB of the
    module docstring), so that its gm/ID is exactly the chosen one: the book takes W3 = W2/2 and
    W4 = W5, which are the same widths up to the change of current density with VSB.
    Returns the devices ('M1'..'M5': ID, gm/ID, L, W, fingers, VGS, VDS, VSB ...) and the capacitors.
    """
    ID1, gm_id1 = opt["ID1"], opt["gm_id1"]
    ids = {"M1": ID1, "M2": 2 * ID1, "M3": ID1, "M4": ID1, "M5": ID1}
    gm_ids = {"M1": gm_id1, **gm_id_cas}
    lengths = {"M1": opt["L1"], **Lcas}
    devices = {}
    for role in ALL_ROLES:
        mos = cfg.device(role, corner, temperature)
        vds, vsb = cfg.bias(role)
        at = dict(GM_ID=gm_ids[role], L=lengths[role])
        jd = cfg.look(role, "ID_W", corner, temperature, **at)
        W = ids[role] / jd
        devices[role] = {
            "device": mos.name, "ID": ids[role], "gm_id": gm_ids[role], "L": lengths[role], "W": W,
            "ng": mos.fingers(W), "jd": jd, "VGS": cfg.vgs(role, corner, temperature, **at), "VDS": vds, "VSB": vsb,
            "gm": gm_ids[role] * ids[role],
        }
    beta, cltot, cself = opt["beta"], opt["cltot"], opt["cself_next"]
    CF = (cltot - cself) / (s.FO * s.G + 1 - beta)
    return {"devices": devices, "CF": CF, "CS": s.G * CF, "CL": s.FO * s.G * CF, "cltot": cltot, "cself": cself,
            "beta": beta, "ID1": ID1, "cfg": cfg.name, "corner": corner, "temperature": temperature}


def area(d: dict) -> float:
    """Gate area of the ten transistors, m^2."""
    return 2 * sum(x["W"] * x["L"] for x in d["devices"].values())


def predict(cfg: Config, s: Spec, d: dict) -> dict:
    """What the lookups say about the sized circuit `d` (from `size`): small-signal parameters of every
    device and the loop quantities of Section 6.2 with the actual sizes (no assumption of
    equal gm/ID or of Cdd1 = Cdd2), for the comparison with ngspice."""
    corner, temperature = d["corner"], d["temperature"]
    dev = d["devices"]
    p = {}
    for role, x in dev.items():
        at = dict(GM_ID=x["gm_id"], L=x["L"])
        W = x["W"]
        get = lambda out: cfg.look(role, out, corner, temperature, **at)
        gm = x["gm"]
        p[role] = {
            "id": x["ID"], "gm": gm, "gds": gm / get("GM_GDS"), "gmb": gm * get("GMB_GM"), "vdsat": get("VDSAT"),
            "cgg": W * get("CGG_W"), "cgd": W * get("CGD_W"), "cgs": W * get("CGS_W"), "cdd": W * get("CDD_W"),
            "css": W * get("CSS_W"), "sth": W * get("STH_W"), "sfl": W * get("SFL_W"),
            "vgs": x["VGS"], "vds": x["VDS"], "vth": get("VT"), "fT": get("GM_CGG") / (2 * math.pi),
            "gamma": get("STH_GM") / (4 * KB * cfg.device(role, corner, temperature).TEMP),
        }
    p1, p2, p3, p4, p5 = (p[r] for r in ALL_ROLES)
    out = loop_quantities(s, d, p1, p2, p3, p4, p5)
    out["devices"] = p
    g_id = {r: dev[r]["gm_id"] for r in dev}
    gam = {r: p[r]["gamma"] for r in p}
    for label, gamma in (("tables", gam), ("book", dict.fromkeys(gam, 0.7))):
        # (6.54) as printed: the inner factor 2 of the M2 term is M2's doubled current
        alpha = 2 * (gamma["M1"] + gamma["M5"] * g_id["M5"] / g_id["M1"] + 2 * gamma["M2"] * g_id["M2"] / g_id["M1"])
        out[f"alpha_{label}"] = alpha
        out[f"vn_{label}"] = math.sqrt(alpha * KB * s.T / (out["beta"] * out["cltot"]))  # (6.53)
    # the same equation written with the transconductances themselves (equal to the printed form, see alpha_by_gm)
    out["alpha_tables_gm"] = alpha_by_gm(gam["M1"], gam["M2"], gam["M5"], p1["gm"], p2["gm"], p5["gm"])
    out["vn_tables_gm"] = math.sqrt(out["alpha_tables_gm"] * KB * s.T / (out["beta"] * out["cltot"]))
    return out


def alpha_by_gm(gamma1, gamma2, gamma5, gm1, gm2, gm5):
    """(6.54) from the transconductances themselves: 2 (γ1 + γ5 gm5/gm1 + γ2 gm2/gm1). The printed form writes the last
    ratio as 2 (γ2/γ1)(gm/ID)2/(gm/ID)1, which is the same because M2 carries twice the current of M1."""
    return 2 * (gamma1 + gamma5 * gm5 / gm1 + gamma2 * gm2 / gm1)


def loop_quantities(s: Spec, d: dict, p1: dict, p2: dict, p3: dict, p4: dict, p5: dict) -> dict:
    """The loop quantities of Section 6.2 from the small-signal parameters of the five devices
    (dicts with gm, gds, gmb, cgg, cgd, cdd, css; from the lookups or from ngspice's operating point),
    the capacitors of `d` and the spec."""
    kappa = (p3["gm"] + p3["gmb"]) / (p3["gm"] + p3["gmb"] + p1["gds"] + p2["gds"])  # (6.43), first line
    cin = p1["cgg"] + p1["cgd"] * p1["gm"] / p3["gm"]  # (6.47)
    beta = d["CF"] / (d["CF"] + d["CS"] + cin)  # (6.46)
    ro_inv = p4["gds"] / (1 + p4["gm"] / p5["gds"]) + p3["gds"] / (1 + p3["gm"] / (p1["gds"] + p2["gds"]))  # (6.51)
    L0 = beta * kappa * p1["gm"] / ro_inv  # (6.50)
    cself = p3["cdd"] + p4["cdd"]
    cltot = (d["CL"] + (1 - beta) * d["CF"]) + cself  # (6.44)
    wu1 = beta * kappa * p1["gm"] / cltot  # (6.42)
    wp2 = (p3["gm"] + p3["gmb"]) / (p1["cdd"] + p3["css"] + p2["cdd"])  # (6.38) with the actual Cdd1
    ratio = wp2 / wu1
    Q, x, pm = pole_ratio_metrics(ratio)
    return {"kappa": kappa, "kappa_book": 1 / (1 + p1["gds"] / p3["gm"] + 2 * p2["gds"] / p2["gm"]), "Cin": cin,
            "beta": beta, "Ro": 1 / ro_inv, "L0": L0, "cself": cself, "rself": cself / (d["CL"] + (1 - beta) * d["CF"]),
            "cltot": cltot, "fu1": wu1 / (2 * math.pi), "fp2": wp2 / (2 * math.pi), "ratio": ratio, "Q": float(Q),
            "fu_over_fu1": float(x), "pm": float(pm), "fu": float(x) * wu1 / (2 * math.pi),
            "ts_model": settling_two_pole(ratio, s.ed) / wu1,
            "L0_652": loop_gain_652(*(p["gm"] / p["gds"] for p in (p2, p3, p4, p5)), beta, kappa)}


# --- the chain of the three examples ------------------------------------------------------------------------

CHOSEN = Config("n-input", "sg13_lv_nmos", "sg13_lv_pmos", "sg13_lv_nmos")  # the outcome of Example 6.4
M1_LENGTHS = (0.13e-6, 0.15e-6, 0.18e-6, 0.2e-6, 0.25e-6, 0.3e-6, 0.35e-6, 0.4e-6)  # the input pair's candidates: the tables' lengths from the shortest (0.13 um,
# in place of the book's 100 nm) to the book's 400 nm
GRID_MAX_L = 5e-6  # longest length of the output-branch scan


def length_grid(cfg: Config) -> np.ndarray:
    """The lengths of the configuration's tables up to GRID_MAX_L (the scan of Example 6.4 runs over them)."""
    lengths = cfg.device("M2").L
    return lengths[lengths <= GRID_MAX_L * (1 + 1e-9)]


def choose(cfg: Config = CHOSEN, s: Spec | None = None, kappa=None, L1: float | None = None) -> dict:
    """Examples 6.4 to 6.6 for one configuration: the lengths of the output branch (the scan and pick of 6.4), the
    input pair (the length of `M1_LENGTHS` with the least current unless L1 is given; the self-loading iteration of 6.5)
    and the sizes (6.6). `kappa` is the first-pass current division of the scan (default: from the tables).

    The scan of 6.4 needs the input pair's length for its current, and 6.5's length depends on the stack: the scan starts
    at the shortest length and is repeated at the length found until the two agree (a fixed point, reached in one repeat
    at most for these circuits)."""
    s = s or Spec()
    lengths = length_grid(cfg)
    guess = float(cfg.device("M1").L[0]) if L1 is None else L1
    for _ in range(5):
        scan = length_scan(cfg, s, lengths, lengths, guess, kappa=kappa)
        pick = pick_lengths(scan, s)
        gm_id_cas, Lcas = stack(s, pick["L23"], pick["L45"])
        by_L1 = {x: optimize(cfg, s, x, gm_id_cas, Lcas, iterations=40) for x in M1_LENGTHS}
        feasible = {x: o for x, o in by_L1.items() if o["feasible"]}
        best = L1 if L1 is not None else min(feasible, key=lambda x: feasible[x]["ID1"])
        if L1 is not None or best == guess:
            break
        guess = best
    L1 = best
    opt = by_L1[L1] if L1 in by_L1 else optimize(cfg, s, L1, gm_id_cas, Lcas, iterations=40)
    return {"cfg": cfg, "spec": s, "scan": scan, "pick": pick, "gm_id_cas": gm_id_cas, "Lcas": Lcas, "by_L1": by_L1,
            "L1": L1, "opt": opt, "design": size(cfg, s, opt, gm_id_cas, Lcas)}


# --- ngspice: the sized OTA in its capacitive feedback network ------------------------------------------

RB = 1e9  # gate bias resistors: they only set the DC level of the gates (the book uses 50 MOhm)
CMFB_GAIN = 1000.0  # ideal common-mode feedback: a controlled source on the gates of M2a,b
STEP = "PULSE(0 10m 1n 20p 20p 1 2)"  # differential input step of the transient simulation
T_STEP = 1e-9 + 10e-12  # time of the step's mid-point


def gate_biases(cfg: Config, d: dict) -> dict:
    """DC voltages of the gate nodes from the lookups (VGS of every device at its design bias):
    `vg1` the common mode of the input, `vb2`..`vb5` the gates of M2..M5."""
    dev = d["devices"]
    vgs = {r: dev[r]["VGS"] for r in ALL_ROLES}
    vdd, vc = cfg.vdd, cfg.v_cas
    if cfg.n_input:  # M1 sources v_cas above VSS (tail), M2 and M3 below VDD, M4 and M5 above VSS
        return {"vg1": vc + vgs["M1"], "vb2": vdd - vgs["M2"], "vb3": vdd - vc - vgs["M3"],
                "vb4": vc + vgs["M4"], "vb5": vgs["M5"]}
    return {"vg1": vdd - vc - vgs["M1"], "vb2": vgs["M2"], "vb3": vc + vgs["M3"],
            "vb4": vdd - vc - vgs["M4"], "vb5": vdd - vgs["M5"]}


def circuit(cfg: Config, d: dict, *, loop: str | None = None, drive: str = "0", corner: str = "tt",
            temperature: int = 27, biases: dict | None = None, ideal_sinks: float | None = None,
            tail: dict | None = None) -> list[str]:
    """The fully differential OTA of Figure 6.15 in the feedback network of Figure 6.1, as netlist lines.

    Ideal parts: the tail current source (2 ID1), the bias voltages of the gates (from the lookups),
    the balun at the input (VSD, with the sources of CS at +-VSD/2) and the common-mode feedback, a
    controlled source that moves the gates of M2a,b until the output common mode is VDD/2 at DC (the
    book also uses an ideal one). The gates are biased through RB, which is open at the signal frequencies.

    Node names: outp, outm (outputs; outp is the output of the column of M1a, inverting with
    respect to its gate ga), ga, gb (gates of M1a,b), xa, xb (fold nodes), ya, yb (nodes between
    M4 and M5), tail. `loop` = None: plain network; "v" or "i": the loop of each half circuit is
    opened at CF, between the node aa (ab) on the side of the output and the gate ga (gb), by a
    voltage source VPA (VPB) of 0 V DC, and driven for Middlebrook's measurement with the
    differential-mode injection: "v" a series voltage (AC +1 in the one loop, -1 in the other),
    "i" a current into aa and ab (+1 A, -1 A). `drive` is the value of the source VSD (e.g. STEP, AC 1 or 0).
    `ideal_sinks` (a capacitance, F): M4 and M5 are replaced by an ideal current source of ID1 with that capacitance in
    parallel (the drain capacitance of M4), to see what the finite impedance of the transistors does to the loop.
    `tail` (a dict with the table device `device`, its `W`, `L`, `ng` and the gate-source voltage `vgs` at its bias): the
    tail is that transistor, its gate on an ideal bias voltage, in place of the ideal current source.
    """
    dev = d["devices"]
    bias = biases or gate_biases(cfg, d)
    mos = {r: cfg.device(r, corner, temperature) for r in ALL_ROLES}
    devices = [*mos.values(), *([tail["device"]] if tail else [])]
    lines = list(tech.header(*{id(m): m for m in devices}.values()))
    n = cfg.n_input
    rail23, rail45, rail1 = ("vdd", "0", "0") if n else ("0", "vdd", "vdd")  # rails of M2/M3, M4/M5 and the tail
    bulk1 = "0" if n else "tail"
    lines += [f"VDD vdd 0 {cfg.vdd}"]
    if tail is None:
        lines += [f"ITAIL {'tail 0' if n else 'vdd tail'} DC {2 * d['ID1']:.6g}"]
    else:
        rail = "0" if n else "vdd"
        lines += [tail["device"].instance("MT", "tail", "vbt", rail, rail, W=tail["W"], L=tail["L"], ng=tail["ng"]),
                  f"VBT vbt 0 {tail['vgs'] if n else cfg.vdd - tail['vgs']:.6g}"]
    for side, g, x, y, out in (("a", "ga", "xa", "ya", "outp"), ("b", "gb", "xb", "yb", "outm")):
        lines += [
            mos["M1"].instance(f"M1{side}", x, g, "tail", bulk1, W=dev["M1"]["W"], L=dev["M1"]["L"], ng=dev["M1"]["ng"]),
            mos["M2"].instance(f"M2{side}", x, "vb2", rail23, rail23, W=dev["M2"]["W"], L=dev["M2"]["L"], ng=dev["M2"]["ng"]),
            mos["M3"].instance(f"M3{side}", out, "vb3", x, rail23, W=dev["M3"]["W"], L=dev["M3"]["L"], ng=dev["M3"]["ng"]),
        ]
        if ideal_sinks is None:
            lines += [
                mos["M4"].instance(f"M4{side}", out, "vb4", y, rail45, W=dev["M4"]["W"], L=dev["M4"]["L"], ng=dev["M4"]["ng"]),
                mos["M5"].instance(f"M5{side}", y, "vb5", rail45, rail45, W=dev["M5"]["W"], L=dev["M5"]["L"], ng=dev["M5"]["ng"]),
            ]
        else:
            lines += [f"ISINK{side} {out} 0 DC {d['ID1']:.6g}" if n else f"ISINK{side} vdd {out} DC {d['ID1']:.6g}",
                      f"CSINK{side} {out} 0 {ideal_sinks:.6g}"]
    lines += [f"VB3 vb3 0 {bias['vb3']:.6g}", f"VCMIN vcmin 0 {bias['vg1']:.6g}", f"VB2N vb2n 0 {bias['vb2']:.6g}",
              f"VCMREF cmref 0 {cfg.v_out}"]
    if ideal_sinks is None:
        lines += [f"VB4 vb4 0 {bias['vb4']:.6g}", f"VB5 vb5 0 {bias['vb5']:.6g}"]
    # ideal CMFB: the gates of M2a,b are moved until the mean of the outputs is VDD/2 (a controlled
    # source behind a 1 GOhm / 1 F integrator: it sets the DC solution and is open at every signal frequency)
    lines += ["ECM1 cmh 0 outp 0 0.5", "ECM2 cms cmh outm 0 0.5", f"ECMFB fb vb2n cms cmref {CMFB_GAIN:g}",
              "RCM fb vb2 1G noisy=0", "CCM vb2 0 1"]
    # the DC solution is found from the design point of the lookups (a transistor tail has more than one solution of
    # the common-mode loop, and ngspice's gmin stepping may land on a spurious one without it)
    x0, y0, t0 = ((cfg.vdd - cfg.v_cas, cfg.v_cas, cfg.v_cas) if n else (cfg.v_cas, cfg.vdd - cfg.v_cas, cfg.vdd - cfg.v_cas))
    nodes = {"outp": cfg.v_out, "outm": cfg.v_out, "xa": x0, "xb": x0, "tail": t0, "ga": bias["vg1"], "gb": bias["vg1"],
             "vb2": bias["vb2"], "fb": bias["vb2"]}
    if ideal_sinks is None:
        nodes |= {"ya": y0, "yb": y0}
    lines += [".nodeset " + " ".join(f"v({node})={value:.6g}" for node, value in nodes.items())]
    # the feedback network: input balun, CS, CF, CL
    lines += [f"VSD sd 0 {drive}", "ESP sp 0 sd 0 0.5", "ESM sm 0 sd 0 -0.5",
              f"CSA sp ga {d['CS']:.6g}", f"CSB sm gb {d['CS']:.6g}",
              f"CLA outp 0 {d['CL']:.6g}", f"CLB outm 0 {d['CL']:.6g}",
              f"RBA ga vcmin {RB:.3g} noisy=0", f"RBB gb vcmin {RB:.3g} noisy=0"]
    if loop is None:
        lines += [f"CFA outp ga {d['CF']:.6g}", f"CFB outm gb {d['CF']:.6g}"]
    else:
        v_ac, i_ac = (1, 0) if loop == "v" else (0, 1)
        lines += [f"CFA outp aa {d['CF']:.6g}", f"CFB outm ab {d['CF']:.6g}",
                  f"VPA aa ga DC 0 AC {v_ac}", f"VPB ab gb DC 0 AC {-v_ac}",
                  f"IA 0 aa DC 0 AC {i_ac}", f"IB 0 ab DC 0 AC {-i_ac}"]
    return lines


def operating_point_lines(cfg: Config, d: dict, sides=("a",), corner: str = "tt", temperature: int = 27) -> list[str]:
    """Control lines that print every device's operating point (m1a_gm, m2a_id, ...), after an `op`."""
    lines = []
    for side in sides:
        for role in ALL_ROLES:
            lines += spice.operating_point(f"{role}{side}", cfg.device(role, corner, temperature))
    return lines


NODES = ("outp", "outm", "xa", "ya", "tail", "vb2", "ga")


def simulate_op(name: str, cfg: Config, d: dict, corner: str = "tt", temperature: int = 27, **options):
    """DC operating point of the plain network: every device of the a side (m1a_gm, ...), the node voltages
    (v(outp), ...) and the supply current (i(vdd)); with the option `tail`, the tail transistor too (mt_id, ...).
    The options are those of `circuit`."""
    tail = [] if options.get("tail") is None else spice.operating_point("MT", options["tail"]["device"])
    deck = ["* folded-cascode OTA: operating point", *circuit(cfg, d, corner=corner, temperature=temperature, **options),
            ".control", "op", *operating_point_lines(cfg, d, corner=corner, temperature=temperature), *tail,
            *[f"print v({n})" for n in NODES], "print i(vdd)", ".endc", ".end"]
    return spice.run(name, deck)


def loop_gain(tv, ti):
    """Middlebrook's loop gain from the voltage-injection ratio Tv = -V(A)/V(B) and the current-injection
    ratio Ti (the current that comes back over the current that goes on): T = (Tv Ti - 1)/(Tv + Ti + 2)."""
    return (tv * ti - 1) / (tv + ti + 2)


def unity_crossing(freq, t):
    """Frequency (log interpolation) where |t| falls through 1, and the phase margin in degrees
    (180 + phase of T, T taken as the return ratio with its low-frequency phase near 0)."""
    mag = np.abs(t)
    k = int(np.nonzero((mag[:-1] >= 1) & (mag[1:] < 1))[0][0])
    w = (0 - np.log(mag[k])) / (np.log(mag[k + 1]) - np.log(mag[k]))
    f = float(np.exp(np.log(freq[k]) + w * (np.log(freq[k + 1]) - np.log(freq[k]))))
    phase = np.unwrap(np.angle(t))
    ph = float(np.degrees(phase[k] + w * (phase[k + 1] - phase[k])))
    return f, 180 + ph if ph < 0 else ph - 180


def simulate_loop_gain(name: str, cfg: Config, d: dict, corner: str = "tt", temperature: int = 27,
                       points: int = 40, fstart: float = 1e3, fstop: float = 1e11, **options) -> dict:
    """Loop gain of the OTA in its feedback network by Middlebrook's double injection (two ac runs):
    returns the frequency vector, T, Tv, Ti, the low-frequency gain (the largest |T|: the plateau between the
    bias resistors' corner and the first pole), the unity-gain frequency and the phase margin. The options are those of `circuit`."""
    raw = {}
    for mode in ("v", "i"):
        deck = [f"* folded-cascode OTA: loop gain, {mode} injection",
                *circuit(cfg, d, loop=mode, drive="DC 0 AC 0", corner=corner, temperature=temperature, **options),
                ".control", "op", f"ac dec {points} {fstart:g} {fstop:g}",
                f"write {name}_{mode}.raw v(aa) v(ga) i(vpa)", ".endc", ".end"]
        raw[mode] = spice.run(f"{name}_{mode}", deck).raw(f"{name}_{mode}.raw")
    f = raw["v"]["frequency"].real
    tv = -raw["v"]["v(aa)"] / raw["v"]["v(ga)"]
    ir = raw["i"]["i(vpa)"]
    ti = (1 - ir) / ir
    t = loop_gain(tv, ti)
    fu, pm = unity_crossing(f, t)
    return {"f": f, "T": t, "Tv": tv, "Ti": ti, "T0": float(np.max(np.abs(t))), "fu": fu, "pm": pm}


def settling_time(t, v, t_edge: float, ed: float, final=None) -> dict:
    """Settling of a step response v(t) that starts at `t_edge`: the final value (the mean of the last
    tenth of the samples unless given), the error |1 - v/final| along the response and the time from the
    edge after which the error stays below `ed` (crossing located by log-linear interpolation)."""
    t, v = np.asarray(t, dtype=float), np.asarray(v, dtype=float)
    final = float(np.mean(v[-max(2, len(v) // 10):])) if final is None else final
    err = np.abs(1 - v / final)
    after = t > t_edge
    outside = np.nonzero(after & (err > ed))[0]
    k = int(outside[-1])
    w = (np.log(ed) - np.log(err[k])) / (np.log(err[k + 1]) - np.log(err[k]))
    t_cross = float(t[k] + w * (t[k + 1] - t[k]))
    return {"final": final, "err": err, "ts": t_cross - t_edge, "t_cross": t_cross}


def simulate_step(name: str, cfg: Config, d: dict, corner: str = "tt", temperature: int = 27, step: str = STEP,
                  t_stop: float = 30e-9, t_step: float = 5e-12, reltol: float = 1e-5, **options) -> dict:
    """Transient response of the plain network to a differential input step: time, differential output
    (positive for a positive input step; the OTA inverts and so does its feedback network), final value
    and the settling to `Spec.ed`-type errors."""
    deck = ["* folded-cascode OTA: step response", *circuit(cfg, d, drive=step, corner=corner, temperature=temperature, **options),
            f".options reltol={reltol:g} vntol=1e-9 abstol=1e-13",
            ".control", "op", f"tran {t_step:g} {t_stop:g} 0 {t_step:g}", "let vod = v(outm) - v(outp)",
            f"write {name}.raw vod v(outp) v(outm)", ".endc", ".end"]
    raw = spice.run(name, deck).raw(f"{name}.raw")
    return {"t": raw["time"].real, "vod": raw["vod"].real, "outp": raw["v(outp)"].real, "outm": raw["v(outm)"].real}


def simulate_noise(name: str, cfg: Config, d: dict, corner: str = "tt", temperature: int = 27,
                   points: int = 40, fstart: float = 1e3, fstop: float = 1e11, **options) -> dict:
    """Output noise (V/sqrt(Hz), differential) of the plain network; the gate bias and common-mode loop
    resistors are noiseless. Returns the frequency vector and the spectrum."""
    deck = ["* folded-cascode OTA: noise", *circuit(cfg, d, drive="DC 0 AC 1", corner=corner, temperature=temperature, **options),
            ".control", "op", f"noise v(outp,outm) VSD dec {points} {fstart:g} {fstop:g}", "setplot noise1",
            f"write {name}.raw onoise_spectrum", ".endc", ".end"]
    raw = spice.run(name, deck).raw(f"{name}.raw")
    return {"f": raw["frequency"].real, "onoise": raw["onoise_spectrum"].real}


def integrate_noise(f, onoise, fmin: float = 1e6):
    """Running rms integral (V) of a noise density in V/sqrt(Hz) from fmin on (trapezoid on the points),
    as an array over the points at and above fmin, and the frequencies of those points."""
    f, onoise = np.asarray(f, dtype=float), np.asarray(onoise, dtype=float)
    keep = f >= fmin
    f, s2 = f[keep], onoise[keep] ** 2
    area_ = np.concatenate(([0.0], np.cumsum(0.5 * (s2[1:] + s2[:-1]) * np.diff(f))))
    return f, np.sqrt(area_)


def simulate_noise_sources(name: str, cfg: Config, d: dict, corner: str = "tt", temperature: int = 27, points: int = 40,
                           fstart: float = 1e6, fstop: float = 1e11) -> dict:
    """ngspice's noise analysis source by source: the output noise (V rms, differential, fstart to fstop) that each
    noise source of each transistor contributes, summed in power over the a and b sides. Returns {"total": V,
    "by_source": {(role, source): V}}; the sources are the model's: "idid" (thermal noise of the channel), "flicker",
    "igig" (induced gate noise) and a few negligible ones."""
    deck = ["* folded-cascode OTA: noise by source", *circuit(cfg, d, drive="DC 0 AC 1", corner=corner, temperature=temperature),
            ".control", "op", f"noise v(outp,outm) VSD dec {points} {fstart:g} {fstop:g} 1", "setplot noise2", "print all",
            ".endc", ".end"]
    res = spice.run(name, deck)
    power = {}
    for role in ALL_ROLES:
        subckt = cfg.device(role, corner, temperature).subckt
        for side in "ab":
            prefix = f"onoise_total_n.x{role.lower()}{side}.n{subckt}_"
            for key, value in res.values.items():
                if key.startswith(prefix):
                    source = key[len(prefix):]
                    power[(role, source)] = power.get((role, source), 0.0) + value**2
    return {"total": res["onoise_total"], "by_source": {k: math.sqrt(v) for k, v in power.items()}}


def thermal_by_transfer(name: str, cfg: Config, d: dict, p: dict, corner: str = "tt", temperature: int = 27,
                        points: int = 40, fstart: float = 1e6, fstop: float = 1e11) -> dict:
    """The thermal noise of each device from the tables: the drain-current noise density of the lookups (`p["devices"]
    [role]["sth"]`, from `predict`) times the squared magnitude of the simulated transfer function from a current source
    across the device's channel to the differential output, integrated like ngspice's noise analysis. Returns {role: V rms}
    for the pair of the role (a and b sides)."""
    rail23, rail45 = ("vdd", "0") if cfg.n_input else ("0", "vdd")
    nodes = {"M1": ("xa", "tail"), "M2": ("xa", rail23), "M3": ("outp", "xa"), "M4": ("outp", "ya"), "M5": ("ya", rail45)}
    out = {}
    for role, (drain, source) in nodes.items():
        run = f"{name}_{role.lower()}"
        deck = [f"* folded-cascode OTA: transfer from the channel noise of {role}",
                *circuit(cfg, d, drive="DC 0 AC 0", corner=corner, temperature=temperature),
                f"ITEST {drain} {source} DC 0 AC 1", ".control", "op", f"ac dec {points} {fstart:g} {fstop:g}",
                f"write {run}.raw v(outp) v(outm)", ".endc", ".end"]
        raw = spice.run(run, deck).raw(f"{run}.raw")
        f = raw["frequency"].real
        s2 = np.abs(raw["v(outp)"] - raw["v(outm)"]) ** 2 * p["devices"][role]["sth"]
        out[role] = math.sqrt(2 * np.sum(0.5 * (s2[1:] + s2[:-1]) * np.diff(f)))
    return out


def plain_ticks(ax, axis: str, ticks) -> None:
    """Plain decimal tick labels at `ticks` on a logarithmic axis (matplotlib's default is 10^n notation)."""
    from matplotlib import ticker

    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(ticker.FixedLocator(ticks))
    target.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    target.set_minor_formatter(ticker.NullFormatter())
