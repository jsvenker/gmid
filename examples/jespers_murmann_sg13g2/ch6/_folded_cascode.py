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

The design flow does not stop at the closed forms: `loop_exact` is the same analysis in closed form for the loop gain (with
the low-frequency Miller effect of the input pair and the body transconductance of the cascodes) and for the pole of the fold node
(with all the node's conductances), and `analyze` is the nodal analysis of the sized circuit (loop gain, step, noise) that the
examples compare with ngspice. The closed forms of the book stay in `loop_quantities` (`L0_650`, `L0_652`, `fp2_638`, ...) for the
book's-formula tables.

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
    L0_margin: float = 0.05  # design margin on L0_min of the flow that sizes with the exact analysis: it covers the
    #                          analysis's own error (about 1 %) and the discrete lengths of the tables
    ratio_min: float = 4.0  # wp2/wu1 of the critically damped loop (Table 6.4), the book's requirement
    gm_id_cas: float = 15.0  # inversion level of M2 to M5 (Example 6.4)
    noise_scale: float = 1.0  # factor on the noise factor alpha of (6.54) in the design curve: the flow sets it (`choose`) so that the
    #                           noise of the small-signal analysis of the sized circuit, which has the noise of the cascodes and the
    #                           actual noise bandwidth that (6.53) leaves out, is the specified one; 1 is the book's equation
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

    @property
    def L0_target(self) -> float:
        """The loop gain the exact-analysis flow designs for: the specification plus its margin."""
        return self.L0_min * (1 + self.L0_margin)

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
        "cgg_w": look("CGG_W"),
        "cgd_w": look("CGD_W"),
        "cbg_w": look("CBG_W"),
        "sfl_w": look("SFL_W"),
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
        "gm_gds": look("GM_GDS"), "wt": look("GM_CGG"), "cgd_cgg": look("CGD_CGG"), "jd": look("ID_W"), "cdd_w": look("CDD_W"),
        "cbg_w": look("CBG_W"), "sfl_w": look("SFL_W"),
        "gamma": look("STH_GM") / (4 * KB * cfg.device("M1", corner, temperature).TEMP),
    }


def noise_factor(s: Spec, gm_id1, gamma1, gamma2, gamma5, gm_id2, gm_id5):
    """alpha of (6.54): 2 (gamma1 + gamma5 g5/g1 + 2 gamma2 g2/g1), g = gm/ID; the book's gamma of
    the spec when it gives one."""
    gamma1, gamma2, gamma5 = (gamma_of(s, g) for g in (gamma1, gamma2, gamma5))
    return 2 * (gamma1 + gamma5 * gm_id5 / gm_id1 + 2 * gamma2 * gm_id2 / gm_id1)


def fold_division(gm_id1, in1: dict, gm_id_cas: dict, b: dict) -> dict:
    """What the fold node does, per unit of ID1, with every conductance of the node: M3 offers (gm3 + gmb3 + gds3)/ID1,
    M1 and M2 leak (gds1 + gds2)/ID1. Returns the current division `kappa` = offered/(offered + leaked) and `ax`, the
    gain from the input gate to the fold node with the output at AC ground, gm1/(offered + leaked): the Miller factor of
    the input pair's gate-drain capacitance around the loop's crossover. The book's (6.43) leaves gds3 out and (6.47)
    takes gm1/gm3 for the gain."""
    g2, g3 = gm_id_cas["M2"], gm_id_cas["M3"]
    offered = g3 * (1 + b["M3"]["gmb_gm"] + 1 / b["M3"]["gm_gds"])
    leaked = gm_id1 / in1["gm_gds"] + 2 * g2 / b["M2"]["gm_gds"]
    return {"kappa": offered / (offered + leaked), "ax": gm_id1 / (offered + leaked)}


def design_curve(s: Spec, gm_id1, in1: dict, gm_id_cas: dict, b: dict, cself: float = 0.0, noise_scale=None):
    """The self-consistent design points of Example 6.5 along the gm/ID vector of M1 (small-signal settling).

    The book sweeps beta and looks, for each beta_k, for the gm/ID where the actual beta (6.46)
    equals it. The actual beta follows from the noise (CLtot, 6.53), the bandwidth (gm1, 6.42) and
    the input pair's transit frequency (Cin, 6.47); with beta = CF/(CF + CS + Cin) the condition is
    a quadratic in beta for each gm/ID:

        cself (1 + G) beta^2 - [A (1 + G) + cself - B] beta + [A - B (FO G + 1)] = 0,
        A = alpha kT / vn^2,  B = (1 + Cgd/Cgg ax) wu1 A / (kappa wT1),

    with CLtot = A/beta and CF = (CLtot - cself)/(FO G + 1 - beta). The smaller root is the one that
    continues the solution for cself = 0; the larger one has CF < 0. `design_curve_sweep` does it as
    the book does, for comparison. kappa and the Miller gain ax are those of `fold_division` (the book's (6.43) and
    (6.47) without their approximations). `b` holds the lookups of M2 to M5 (`branch`); the shapes of its entries,
    of `gm_id1`, of `cself` and of `noise_scale` (default `s.noise_scale`) broadcast against each other. Returns arrays
    (NaN where there is no solution).
    """
    gm_id1 = np.asarray(gm_id1, dtype=float)
    wu1 = 2 * math.pi * s.fu1
    alpha = (s.noise_scale if noise_scale is None else noise_scale) * noise_factor(s, gm_id1, in1["gamma"], b["M2"]["gamma"], b["M5"]["gamma"], gm_id_cas["M2"], gm_id_cas["M5"])
    A = alpha * KB * s.T / s.vod_noise**2
    fold = fold_division(gm_id1, in1, gm_id_cas, b)
    kappa = fold["kappa"]
    c = 1 + in1["cgd_cgg"] * fold["ax"]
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
        "Cgg1": Cgg1, "Cin": Cgg1 * c, "ax": fold["ax"], "alpha": alpha, "fT1": in1["wt"] / (2 * math.pi),
        "wu1": np.full(gm_id1.shape, wu1),
    }


def design_curve_sweep(s: Spec, gm_id1, in1: dict, gm_id_cas: dict, b: dict, cself=0.0, betas=None):
    """The same points as `design_curve`, found as the book does: a for-loop over beta_k with a
    vector of gm/ID, and the entry of the vector where the actual beta is nearest to beta_k. The
    required unity-gain frequency may depend on beta and gm/ID (`Spec.wu1_required`: slewing).
    Returns (gm/ID1, ID1, beta_k) of the matched points, NaN where beta_k is outside the vector's range."""
    gm_id1 = np.asarray(gm_id1, dtype=float)
    if betas is None:
        betas = s.beta_max * np.arange(0.2, 1.0005, 0.001)
    alpha = s.noise_scale * noise_factor(s, gm_id1, in1["gamma"], b["M2"]["gamma"], b["M5"]["gamma"], gm_id_cas["M2"], gm_id_cas["M5"])
    fold = fold_division(gm_id1, in1, gm_id_cas, b)
    kappa = fold["kappa"]
    out_gm_id = np.full(len(betas), np.nan)
    out_id = np.full(len(betas), np.nan)
    for j, beta in enumerate(betas):
        cltot = alpha / beta * KB * s.T / s.vod_noise**2
        CF = (cltot - cself) / (s.FO * s.G + 1 - beta)
        CS = s.G * CF
        gm1 = s.wu1_required(beta, gm_id1) * cltot / beta / kappa
        cin = gm1 / in1["wt"] * (1 + in1["cgd_cgg"] * fold["ax"])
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
    return float(np.nanmin(design_curve(s, g, in1, gm_id_cas, b, 0.0)["ID1"]))


def edge_gm_id1(cfg: Config, s: Spec, L1: float, L23: float = 0.5e-6, L45: float = 0.5e-6):
    """The inversion level of the input pair with the least current among the self-consistent designs of a stack (no
    self-loading), or None where it has none: for a curve without an interior minimum, the end of the range of designs."""
    g = np.arange(5, 27.0001, 0.05)
    gm_id_cas, Lcas = stack(s, L23, L45)
    b = {r: branch(cfg, r, s.gm_id_cas, Lcas[r]) for r in ROLES}
    ID1 = design_curve(s, g, input_pair(cfg, L1, g), gm_id_cas, b, 0.0)["ID1"]
    return float(g[np.nanargmin(ID1)]) if np.isfinite(ID1).any() else None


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
        curve = design_curve(s, gm_id1, in1, gm_id_cas, b, cself)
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
             ("gm_id1", "beta", "cltot", "CF", "kappa", "gm1", "ID1", "Cgg1", "Cin", "ax", "alpha", "fT1")}
    return {
        "feasible": True, "L1": L1, **point, "cself": last["cself"], "cself_next": last["cself_next"],
        "converged": abs(last["cself_next"] / last["cself"] - 1) < 1e-3,
        "rself": last["cself"] / (point["cltot"] - last["cself"]), "cself_over_cltot": last["cself"] / point["cltot"],
        "history": history, "curve": curve, "gm_id1_axis": gm_id1, "in1": in1, "branch": b,
    }


# --- choosing the lengths of the output branch --------------------------------------------------------


def provisional_gm_id1(cfg: Config, L1: float) -> float:
    """The inversion level of the input pair that the first pass of the scan assumes: `FIRST_PASS_GM_ID1`, or the
    highest whole number below it at which the device's tables have a value at L1 (the 3.3 V devices end earlier)."""
    g = FIRST_PASS_GM_ID1
    while g > 8 and not all(np.isfinite(float(cfg.look("M1", q, GM_ID=g, L=L1))) for q in ("GM_GDS", "ID_W", "GM_CGG", "CDD_W")):
        g -= 1.0
    return g


def length_scan(cfg: Config, s: Spec, L23, L45, L1: float, gm_id1: float | None = None, kappa=None,
                beta_over_max: float = FIRST_PASS_BETA, passes: int = 6, calibrate: bool = False) -> dict:
    """Example 6.4 over a grid of lengths, L2 = L3 = L23 and L4 = L5 = L45 as in the book, at the inversion level
    `s.gm_id_cas` of all four devices. Arrays [i, j] run over L23[i], L45[j].

    The book's design-time estimates: `L0_652`, (6.52) with the first-pass feedback factor (`beta_over_max` beta_max) and
    current division `kappa` (default: from the tables of the configuration, `first_pass_kappa`; the book's 0.7 is
    `BOOK_KAPPA`), and `fp2_book`, (6.38) with Cdd1 = Cdd2, with its ratio to fu1 in `ratio_book`.

    The exact analysis (`loop_exact`): the input pair of length L1 at the inversion level `gm_id1` (default: the first
    pass's, `provisional_gm_id1`) with the self-consistent design of Example 6.5 (the design curve with the self-loading
    iterated) for every pair at once, and from it `L0` (with the low-frequency Miller effect of the input pair), `fp2`
    (the fold node with all its conductances and the actual Cdd1), `ratio` = fp2/fu1, the current `ID1` and the
    feedback factor `beta` of that design. NaN where the design has no solution. With `calibrate`, the pairs that meet
    both limits get the noise factor of their own (`nu`, relative to `s.noise_scale`), found so that the small-signal
    analysis of the pair's design has the specified noise: the current of the pairs is then the current at the specified
    noise, with the noise of the cascodes and the true noise bandwidth that (6.53) leaves out."""
    L23, L45 = np.asarray(L23, dtype=float), np.asarray(L45, dtype=float)
    g = s.gm_id_cas
    b2, b3, b4, b5 = (branch(cfg, r, g, L) for r, L in (("M2", L23), ("M3", L23), ("M4", L45), ("M5", L45)))
    gm_id1 = provisional_gm_id1(cfg, L1) if gm_id1 is None else float(gm_id1)
    # the book's estimates
    kappa_book = first_pass_kappa(cfg, s, L23, L1, gm_id1) if kappa is None else kappa
    kappa_book = np.broadcast_to(np.asarray(kappa_book, dtype=float), L23.shape)
    L0_652 = loop_gain_652(b2["gm_gds"][:, None], b3["gm_gds"][:, None], b4["gm_gds"][None, :], b5["gm_gds"][None, :],
                           beta_over_max * s.beta_max, kappa_book[:, None])
    fp2_book = fp2_638(g, b2, b3)
    # the exact analysis: every pair's design at once
    in1 = input_pair(cfg, L1, gm_id1)
    col = lambda b: {k: v[:, None] for k, v in b.items()}
    row = lambda b: {k: v[None, :] for k, v in b.items()}
    bb = {"M2": col(b2), "M3": col(b3), "M4": row(b4), "M5": row(b5)}
    gm_cas = {r: g for r in ROLES}
    pole = fold_pole(g, in1, gm_id1, col(b2), col(b3))[:, 0]  # per unit of current: the same for every ID1 (n_i,)
    nu = np.full((len(L23), len(L45)), s.noise_scale)

    def design():
        cself = np.zeros(nu.shape)
        for _ in range(passes):
            curve = design_curve(s, gm_id1, in1, gm_cas, bb, cself, noise_scale=nu)
            cself = curve["ID1"] * g * (bb["M3"]["cdd_gm"] + bb["M4"]["cdd_gm"])
        p = per_current_devices(s, g, in1, bb, gm_id1, curve["ID1"], curve["Cgg1"])
        return curve, p, loop_exact(*[p[r] for r in ALL_ROLES], curve["CF"], s.G * curve["CF"], s.FO * s.G * curve["CF"])

    curve, p, e = design()
    if calibrate:
        both = np.isfinite(curve["ID1"]) & (e["L0"] >= s.L0_target) & (pole[:, None] >= s.ratio_min * s.fu1)
        fn = np.logspace(6, 11, 5 * 20 + 1)
        for _ in range(3):
            for i, j in zip(*np.nonzero(both)):
                q = {r: {k: float(v[i, j]) for k, v in p[r].items()} for r in ALL_ROLES}
                CF = float(curve["CF"][i, j])
                v = integrate_power(fn, noise_model(q, CF, s.G * CF, s.FO * s.G * CF, fn)["onoise"] ** 2)
                nu[i, j] *= (v / s.vod_noise) ** 2
            curve, p, e = design()
    return {"L23": L23, "L45": L45, "L1": L1, "gm_id1": gm_id1, "L0": e["L0"], "fp2": pole, "ratio": pole[:, None] / s.fu1 * np.ones(e["L0"].shape),
            "ID1": curve["ID1"], "beta": curve["beta"], "CF": curve["CF"], "kappa": e["kappa"], "nu": nu, "L0_652": L0_652, "fp2_book": fp2_book,
            "ratio_book": fp2_book[:, None] / s.fu1 * np.ones(L0_652.shape), "kappa_first_pass": kappa_book, "beta_first_pass": beta_over_max * s.beta_max,
            "fT3": b3["fT"], "b": {"M2": b2, "M3": b3, "M4": b4, "M5": b5}}


def per_current_devices(s: Spec, g, in1: dict, bb: dict, gm_id1, ID1, Cgg1) -> dict:
    """Small-signal parameters of the five devices of a design of drain current `ID1` of the input pair (M2 carries twice that
    current), from the per-width and per-gm lookups: {role: {gm, gmb, gds, cgg, cgd, cbg, cdd, css, sth, sfl}}, the dicts
    `loop_exact` and the small-signal model take. `bb` holds the lookups of M2 to M5 (`branch`), arrays that broadcast
    against ID1 and `Cgg1`, `in1` those of the input pair (`input_pair`)."""
    zero = 0.0 * ID1
    kT4 = 4 * KB * s.T

    def device(I, gm, gm_gds, jd, lk, gamma, gmb_gm=0.0, cgg=None, cgd=None, cdd=None, css=None):
        W = I / jd
        return {"gm": gm, "gmb": gm * gmb_gm, "gds": gm / gm_gds, "cgg": W * lk["cgg_w"] if cgg is None else cgg,
                "cgd": W * lk["cgd_w"] if cgd is None else cgd, "cbg": W * lk["cbg_w"],
                "cdd": W * lk["cdd_w"] if cdd is None else cdd, "css": W * lk["css_w"] if css is None else css,
                "sth": kT4 * gamma * gm, "sfl": W * lk["sfl_w"]}

    p = {"M1": device(ID1, gm_id1 * ID1, in1["gm_gds"], in1["jd"], {**in1, "cgg_w": 0.0, "cgd_w": 0.0, "css_w": 0.0}, in1["gamma"],
                      cgg=Cgg1, cgd=Cgg1 * in1["cgd_cgg"], css=zero)}
    p["M2"] = device(2 * ID1, 2 * g * ID1, bb["M2"]["gm_gds"], bb["M2"]["jd"], bb["M2"], bb["M2"]["gamma"])
    p["M3"] = device(ID1, g * ID1, bb["M3"]["gm_gds"], bb["M3"]["jd"], bb["M3"], bb["M3"]["gamma"], bb["M3"]["gmb_gm"], cdd=g * ID1 * bb["M3"]["cdd_gm"])
    p["M4"] = device(ID1, g * ID1, bb["M4"]["gm_gds"], bb["M4"]["jd"], bb["M4"], bb["M4"]["gamma"], bb["M4"]["gmb_gm"], cdd=g * ID1 * bb["M4"]["cdd_gm"])
    p["M5"] = device(ID1, g * ID1, bb["M5"]["gm_gds"], bb["M5"]["jd"], bb["M5"], bb["M5"]["gamma"])
    return p


def fold_pole(g, in1: dict, gm_id1, b2: dict, b3: dict):
    """The pole of the fold node, Hz, for the input pair at `gm_id1`: (gm3 + gmb3 + gds3 + gds1 + gds2)/(2 pi (Cdd1 + Css3 +
    Cdd2)) per unit of ID1 (the pole does not depend on the current). With `b2`, `b3` of any shape."""
    offered = g * (1 + b3["gmb_gm"] + 1 / b3["gm_gds"])
    leaked = gm_id1 / in1["gm_gds"] + 2 * g / b2["gm_gds"]
    cap = in1["cdd_w"] / in1["jd"] + b3["css_w"] / b3["jd"] + 2 * b2["cdd_w"] / b2["jd"]
    return (offered + leaked) / cap / (2 * math.pi)


def pick_lengths(scan: dict, s: Spec, flow: str = "exact") -> dict:
    """The pair of lengths of `length_scan` that the requirements leave.

    flow "exact" (the exact analysis): L0 at least `s.L0_target` and wp2/wu1 at least `s.ratio_min`, and among the pairs that
    meet both the least current (the scan's, at the specified noise when it was calibrated). flow "book" (the book's closed
    forms): L0 by (6.52) at least `s.L0_min`, wp2/wu1 by (6.38) with Cdd1 = Cdd2 at least `s.ratio_min`, and among the pairs
    that meet both the least current. Where no pair meets both, the pair with the highest pole ratio among those with the
    L0 (the best the device can do), and where none has the L0, the highest L0. `rule` says which."""
    if flow == "exact":
        L0, ratio, target = scan["L0"], scan["ratio"], s.L0_target
    else:
        L0, ratio, target = scan["L0_652"], scan["ratio_book"], s.L0_min
    ID1 = scan["ID1"]
    have_L0 = (L0 >= target) & (np.isfinite(ID1) if flow == "exact" else True)  # the closed forms need no design of the input pair
    good = have_L0 & (ratio >= s.ratio_min)
    if good.any():
        rule, score = "meets both", np.where(good, -np.where(np.isfinite(ID1), ID1, 1e3), -np.inf)
    elif have_L0.any():
        rule, score = "best pole ratio at the L0 limit", np.where(have_L0, ratio, -np.inf)
    else:
        rule, score = "highest L0", np.where(np.isfinite(L0), L0, -np.inf)
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)
    return {"i": int(i), "j": int(j), "L23": float(scan["L23"][i]), "L45": float(scan["L45"][j]), "rule": rule, "flow": flow,
            "L0": float(scan["L0"][i, j]), "L0_652": float(scan["L0_652"][i, j]), "fp2": float(scan["fp2"][i]), "fp2_book": float(scan["fp2_book"][i]),
            "ratio": float(scan["ratio"][i, j]), "ratio_book": float(scan["ratio_book"][i, j]), "ID1": float(ID1[i, j]), "nu": float(scan["nu"][i, j]),
            "fT3": float(scan["fT3"][i]), "kappa": float(scan["kappa"][i, j]), "kappa_first_pass": float(scan["kappa_first_pass"][i]),
            "beta": float(scan["beta"][i, j]), "beta_first_pass": float(scan["beta_first_pass"]), "gm_id1": float(scan["gm_id1"])}


def stack_choice(cfg: Config, s: Spec, L1: float, flow: str = "exact", kappa=None, gm_id1: float | None = None, lengths=None,
                 rounds: int = 4, calibrate: bool = True) -> tuple:
    """The lengths of the output branch for an input pair of length L1: the scan and the pick of Example 6.4, repeated
    with the input pair at the inversion level that Example 6.5 finds for the pair picked, until the two agree (the pole
    and the loop gain of the exact analysis depend on the input pair, which depends on the lengths: a fixed point that
    the second round reaches to within 0.3 S/A). With `calibrate` (and the exact flow) the scan's currents are those at the
    specified noise (`length_scan`). Returns (scan, pick, opt) with `opt` the self-consistent design of the picked stack at
    the noise factor of its pair (None where there is none); the numbers of `pick` (L0, fp2, ratio, ID1, gm_id1, beta) are those of
    that design, evaluated by the exact analysis, the ones of the last scan otherwise (`first_scan`: those of the first
    pass, the design-time estimate before the input pair is known)."""
    lengths = length_grid(cfg) if lengths is None else lengths
    g1 = provisional_gm_id1(cfg, L1) if gm_id1 is None else gm_id1
    first = None
    for _ in range(rounds):
        scan = length_scan(cfg, s, lengths, lengths, L1, gm_id1=g1, kappa=kappa, calibrate=calibrate and flow == "exact")
        if not np.isfinite(scan["ID1"]).any():  # no design at this inversion level of the input pair: the one of the least current
            g_edge = edge_gm_id1(cfg, s, L1)
            if g_edge is not None:
                g1 = g_edge
                scan = length_scan(cfg, s, lengths, lengths, L1, gm_id1=g1, kappa=kappa, calibrate=calibrate and flow == "exact")
        pick = pick_lengths(scan, s, flow)
        first = first or pick
        gm_id_cas, Lcas = stack(s, pick["L23"], pick["L45"])
        s_pair = dataclasses.replace(s, noise_scale=pick["nu"])
        opt = optimize(cfg, s_pair, L1, gm_id_cas, Lcas, iterations=12)
        if not opt["feasible"] or abs(opt["gm_id1"] - g1) < 0.3:
            break
        g1 = opt["gm_id1"]
    pick["first_scan"] = {k: first[k] for k in ("L23", "L45", "L0", "fp2", "ratio", "ID1", "gm_id1", "L0_652", "ratio_book", "kappa_first_pass")}
    if not opt["feasible"]:
        return scan, pick, None
    d = size(cfg, s_pair, opt, gm_id_cas, Lcas)
    q = predict(cfg, s_pair, d)
    pick.update(L0=q["L0"], fp2=q["fp2"], ratio=q["ratio"], ID1=opt["ID1"], gm_id1=opt["gm_id1"], beta=q["beta"], kappa=q["kappa"],
                L0_652=q["L0_652"])
    return scan, pick, opt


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
            "cgg": W * get("CGG_W"), "cgd": W * get("CGD_W"), "cgs": W * get("CGS_W"), "cbg": W * get("CBG_W"), "cdd": W * get("CDD_W"),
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


def loop_exact(p1: dict, p2: dict, p3: dict, p4: dict, p5: dict, CF, CS, CL) -> dict:
    """The loop of the folded cascode from the small-signal parameters of its devices and the capacitors, by nodal analysis
    of the half circuit in differential mode: the tail is a virtual ground, the gates of M2 to M5 are at AC ground, the
    input gate is driven through the capacitive network. Each `p` is a dict with gm, gmb, gds, cgg, cgd, cdd, css (numbers
    or arrays of one shape; gmb only matters for M3 and M4); the capacitors CF, CS, CL are in the same units.

    Low frequency (the loop's plateau, the output node open): M3 offers the conductance G3 = gm3 + gmb3 + gds3 to the
    current of M1 and M1 and M2 leak gds12 = gds1 + gds2, so kappa = G3/(G3 + gds12); the conductance at the output is that
    of the two branches, 1/Ro = gds3 gds12/(gds12 + gds3 + gm3 + gmb3) + gds4 gds5/(gds4 + gds5 + gm4 + gmb4), and the gain
    from the input gate is A0 = gm1 kappa Ro. The feedback factor is that of the capacitive divider CF/(CF + CS + Cin)
    with the input capacitance Cin = Cgg1 + Cgd1 |gain from the gate to the fold node|, and that gain is not the same at the
    two ends of the loop: A0 (gds3 + 1/Ro4)/G3 at low frequency (the fold node follows the high gain of the OTA), only
    gm1/(G3 + gds12) at the crossover, where the output is held by the load capacitance. So the loop gain of the plateau is
    L0 = beta_lf A0 with beta_lf < beta, the feedback factor at the crossover, which sets the unity-gain frequency
    wu1 = beta kappa gm1/CLtot with CLtot = CL + (1 - beta) CF + Cdd3 + Cdd4, and the pole of the fold node is
    wp2 = (G3 + gds12)/(Cdd1 + Css3 + Cdd2)."""
    G3 = p3["gm"] + p3["gmb"]
    G4 = p4["gm"] + p4["gmb"]
    gds12 = p1["gds"] + p2["gds"]
    gx = G3 + p3["gds"] + gds12
    kappa = (G3 + p3["gds"]) / gx
    g_up = p3["gds"] * gds12 / (gds12 + p3["gds"] + G3)
    g_dn = p4["gds"] * p5["gds"] / (p4["gds"] + p5["gds"] + G4)
    A0 = p1["gm"] * kappa / (g_up + g_dn)
    ax_hf = p1["gm"] / gx
    ax_lf = A0 * (p3["gds"] + g_dn) / (G3 + p3["gds"])
    cin = p1["cgg"] + p1["cgd"] * ax_hf
    cin_lf = p1["cgg"] + p1["cgd"] * ax_lf
    beta = CF / (CF + CS + cin)
    beta_lf = CF / (CF + CS + cin_lf)
    cself = p3["cdd"] + p4["cdd"]
    cload = CL + (1 - beta) * CF
    cltot = cload + cself
    wu1 = beta * kappa * p1["gm"] / cltot
    wp2 = gx / (p1["cdd"] + p3["css"] + p2["cdd"])
    return {"kappa": kappa, "Ro": 1 / (g_up + g_dn), "A0": A0, "Ax_hf": ax_hf, "Ax_lf": ax_lf, "Cin": cin, "Cin_lf": cin_lf, "beta": beta,
            "beta_lf": beta_lf, "L0": beta_lf * A0, "cself": cself, "rself": cself / cload, "cltot": cltot, "fu1": wu1 / (2 * math.pi),
            "fp2": wp2 / (2 * math.pi), "ratio": wp2 / wu1}


def loop_quantities(s: Spec, d: dict, p1: dict, p2: dict, p3: dict, p4: dict, p5: dict) -> dict:
    """The loop quantities of Section 6.2 from the small-signal parameters of the five devices
    (dicts with gm, gds, gmb, cgg, cgd, cdd, css; from the lookups or from ngspice's operating point),
    the capacitors of `d` and the spec: the exact analysis (`loop_exact`, with the unity-gain frequency and the phase
    margin of the two-pole loop of Table 6.4) and, apart, the book's closed forms with the same parameters:
    (6.43) `kappa_book`, (6.47) and (6.46) `Cin_book`, `beta_book`, (6.50) with (6.51) `L0_650`, (6.52) `L0_652`,
    (6.42) `fu1_book` and (6.38) `fp2_638`."""
    e = loop_exact(p1, p2, p3, p4, p5, d["CF"], d["CS"], d["CL"])
    Q, x, pm = pole_ratio_metrics(e["ratio"])
    G3 = p3["gm"] + p3["gmb"]
    kappa_b = G3 / (G3 + p1["gds"] + p2["gds"])  # (6.43), first line
    cin_b = p1["cgg"] + p1["cgd"] * p1["gm"] / p3["gm"]  # (6.47)
    beta_b = d["CF"] / (d["CF"] + d["CS"] + cin_b)  # (6.46)
    ro_inv_b = p4["gds"] / (1 + p4["gm"] / p5["gds"]) + p3["gds"] / (1 + p3["gm"] / (p1["gds"] + p2["gds"]))  # (6.51)
    cltot_b = d["CL"] + (1 - beta_b) * d["CF"] + e["cself"]  # (6.44)
    wp2_b = G3 / (p1["cdd"] + p3["css"] + p2["cdd"])  # (6.38) with the actual Cdd1
    return {**e, "Q": float(Q), "fu_over_fu1": float(x), "pm": float(pm), "fu": float(x) * e["fu1"],
            "ts_model": settling_two_pole(e["ratio"], s.ed) / (2 * math.pi * e["fu1"]),
            "kappa_book": kappa_b, "Cin_book": cin_b, "beta_book": beta_b, "L0_650": beta_b * kappa_b * p1["gm"] / ro_inv_b,
            "fu1_book": beta_b * kappa_b * p1["gm"] / cltot_b / (2 * math.pi), "fp2_638": wp2_b / (2 * math.pi),
            "L0_652": loop_gain_652(*(p["gm"] / p["gds"] for p in (p2, p3, p4, p5)), beta_b, kappa_b)}


# --- the chain of the three examples ------------------------------------------------------------------------

CHOSEN = Config("n-input", "sg13_lv_nmos", "sg13_lv_pmos", "sg13_lv_nmos")  # the outcome of Example 6.4
M1_LENGTHS = (0.13e-6, 0.15e-6, 0.18e-6, 0.2e-6, 0.25e-6, 0.3e-6, 0.35e-6, 0.4e-6)  # the input pair's candidates: the tables' lengths from the shortest (0.13 um,
# in place of the book's 100 nm) to the book's 400 nm
GRID_MAX_L = 5e-6  # longest length of the output-branch scan


def length_grid(cfg: Config) -> np.ndarray:
    """The lengths of the configuration's tables up to GRID_MAX_L (the scan of Example 6.4 runs over them)."""
    lengths = cfg.device("M2").L
    return lengths[lengths <= GRID_MAX_L * (1 + 1e-9)]


def model_noise(cfg: Config, s: Spec, d: dict) -> float:
    """Integrated differential output noise (V rms, from 1 MHz) of the sized design `d` by the small-signal analysis."""
    p = predict(cfg, s, d)["devices"]
    fn = np.logspace(6, 11, 5 * 40 + 1)
    return integrate_power(fn, noise_model(p, d["CF"], d["CS"], d["CL"], fn)["onoise"] ** 2)


def choose(cfg: Config = CHOSEN, s: Spec | None = None, flow: str = "exact", kappa=None, L1: float | None = None,
           calibrate: bool = True) -> dict:
    """Examples 6.4 to 6.6 for one configuration: the lengths of the output branch (the scan and pick of 6.4, `flow` as in
    `pick_lengths`), the input pair (the length of `M1_LENGTHS` with the least current unless L1 is given; the
    self-loading iteration of 6.5) and the sizes (6.6). `kappa` is the first-pass current division of the book's flow
    (default: from the tables).

    The scan of 6.4 needs the input pair's length and inversion level, and 6.5's length depends on the stack: the scan
    starts at the shortest length and is repeated at the length found until the two agree (a fixed point, reached in one
    repeat at most for these circuits). With `calibrate` the noise factor of the design curve (`Spec.noise_scale`) is
    adjusted until the small-signal analysis of the sized circuit has the specified noise (`Spec.vod_noise`): the noise
    equation (6.53) with (6.54) counts M1, M2 and M5 only and takes the noise bandwidth of a single-pole loop, so its design
    differs from the specified noise by a few percent. In the exact flow the scan has it for every pair, in the final design it
    is fine-tuned. The result carries the spec used (`spec`) and the history of the adjustment (`calibration`: the scale and
    the analysis's noise of each pass)."""
    s0 = s or Spec()
    guess = float(cfg.device("M1").L[0]) if L1 is None else L1
    g1 = None
    for _ in range(5):
        scan, pick, _ = stack_choice(cfg, s0, guess, flow, kappa, g1, calibrate=calibrate)
        gm_id_cas, Lcas = stack(s0, pick["L23"], pick["L45"])
        s_pair = dataclasses.replace(s0, noise_scale=pick["nu"])
        by_L1 = {x: optimize(cfg, s_pair, x, gm_id_cas, Lcas, iterations=40) for x in M1_LENGTHS}
        feasible = {x: o for x, o in by_L1.items() if o["feasible"]}
        best = L1 if L1 is not None else min(feasible, key=lambda x: feasible[x]["ID1"])
        if L1 is not None or best == guess:
            break
        guess, g1 = best, by_L1[best]["gm_id1"]
    L1 = best
    scale, history = pick["nu"], []
    for _ in range(5):
        s = dataclasses.replace(s0, noise_scale=scale)
        opt = optimize(cfg, s, L1, gm_id_cas, Lcas, iterations=40)
        design = size(cfg, s, opt, gm_id_cas, Lcas)
        noise = model_noise(cfg, s, design)
        history.append({"scale": scale, "noise": noise})
        new = scale * (noise / s0.vod_noise) ** 2
        if not calibrate or abs(new / scale - 1) < 0.004:
            break
        scale = new
    return {"cfg": cfg, "spec": s, "scan": scan, "pick": pick, "gm_id_cas": gm_id_cas, "Lcas": Lcas, "by_L1": by_L1,
            "L1": L1, "opt": opt, "design": design, "flow": flow, "calibration": history}


# --- the small-signal circuit: nodal analysis of the sized OTA ----------------------------------------------------------
#
# The half circuit in differential mode (the tail is a virtual ground, the gates of M2 to M5 are at AC ground) with
# the capacitive network around it: four nodes, the gate of the input pair `g`, the fold node `x`, the output `o` and the
# node `y` between M4 and M5, with the conductances and the capacitances that the lookups give at the sizes of the design
# (gm, gmb, gds, Cgg, Cgd, Cdd, Css of each device). The caps of a device: gate to source and bulk Cgg - Cgd, gate to drain
# Cgd (only M1's matters, the other gates are at AC ground), drain Cdd - Cgd and source Css - Cgs to the bulk; the gate
# and source terms of M2 to M5 are lumped in their Cdd and Css. The loop gain is measured as ngspice's bench does it
# (Middlebrook's double injection at CF), the step response is the closed loop's, and the noise of each device is its
# channel current source (the tables' STH and SFL) with the transfer function to the output.

PARTITION_D = 0.39  # share of the intrinsic gate charge that the drain terminal carries in saturation (Ward and Dutton's
#                     40/60 split; PSP's own capacitance matrix gives 0.33 to 0.40 for the devices of these designs)
SOURCE_TO_DRAIN = 1.12  # the drain charge's dependence on the source voltage over its dependence on the gate voltage
#                         (the extra 12 %: the bulk's share; 1.09 to 1.16 in PSP's matrix)


def transcapacitance(q: dict) -> float:
    """The drain charge's dependence on the gate voltage, in farad, of a device in saturation from the tables: the
    intrinsic gate capacitance Cgg - 2 Cgd (the overlaps are the tables' Cgd on each side, the intrinsic Cgd of a device in
    saturation is nil) less the bulk's Cbg, times the drain's share of the charge. The tables hold the symmetric
    capacitances only (Cgg, Cgs, Cgd, Cdd, Css, Cbg), but the matrix of the model is not symmetric: the drain current
    responds to the gate and to the source through this capacitance, which the nodal model adds."""
    return PARTITION_D * max(q["cgg"] - 2 * q["cgd"] - q["cbg"], 0.0)


def _conductance_capacitance(p: dict, CF, CS, CL, loop_open: bool = False):
    """G and C (4 x 4, or 5 x 5 with the node `a` on the output side of CF when `loop_open`) of the half circuit."""
    g1, g2, g3, g4, g5 = (p[r] for r in ALL_ROLES)
    n = 5 if loop_open else 4
    G3, G4 = g3["gm"] + g3["gmb"], g4["gm"] + g4["gmb"]
    G, C = np.zeros((n, n)), np.zeros((n, n))
    G[1, 0] += g1["gm"]                                           # M1: gm1 vg + gds1 vx leave the fold node
    G[1, 1] += g1["gds"] + g2["gds"] + G3 + g3["gds"]             # with M2's gds and M3's source current (gm3 + gmb3 + gds3) vx
    G[1, 2] -= g3["gds"]
    G[2, 1] -= G3 + g3["gds"]                                     # M3's current enters the output
    G[2, 2] += g3["gds"] + g4["gds"]
    G[2, 3] -= G4 + g4["gds"]                                     # M4 takes it on to the node y
    G[3, 2] -= g4["gds"]
    G[3, 3] += G4 + g4["gds"] + g5["gds"]

    def cap(i, j, value):
        C[i, i] += value
        if j is not None:
            C[j, j] += value
            C[i, j] -= value
            C[j, i] -= value

    cap(0, None, g1["cgg"] - g1["cgd"] + CS)
    cap(0, 1, g1["cgd"])
    C[1, 0] -= transcapacitance(g1)                               # M1's drain current also follows the gate through its channel charge
    C[2, 1] += SOURCE_TO_DRAIN * transcapacitance(g3)            # M3 and M4: the drain current follows the source voltage
    C[2, 3] += SOURCE_TO_DRAIN * transcapacitance(g4)
    cap(1, None, g1["cdd"] - g1["cgd"] + g2["cdd"] + g3["css"])
    cap(2, None, g3["cdd"] + g4["cdd"] + CL)
    cap(3, None, g4["css"] + g5["cdd"])
    cap(4 if loop_open else 0, 2, CF)
    return G, C


def loop_gain_model(p: dict, CF, CS, CL, freq) -> np.ndarray:
    """The loop gain T(f) of the small-signal circuit by Middlebrook's double injection at CF, as `simulate_loop_gain` does
    it in ngspice: T = (Tv Ti - 1)/(Tv + Ti + 2) with the voltage-injection ratio Tv = -V(a)/V(g) and the current-injection
    ratio Ti = (1 - ir)/ir of the loop opened between the output side of CF (a) and the gate (g)."""
    G, C = _conductance_capacitance(p, CF, CS, CL, loop_open=True)
    freq = np.asarray(freq, dtype=float)
    Y = G[None] + 2j * np.pi * freq[:, None, None] * C[None]
    n = 5
    M = np.zeros((len(freq), n + 1, n + 1), dtype=complex)
    M[:, :n, :n] = Y
    M[:, 4, n] += 1     # the source VPA carries ir from a to g
    M[:, 0, n] -= 1
    M[:, n, 4] += 1     # v(a) - v(g) = injected voltage
    M[:, n, 0] -= 1
    rhs = np.zeros((len(freq), n + 1), dtype=complex)
    rhs[:, n] = 1
    sol = np.linalg.solve(M, rhs[..., None])[..., 0]
    tv = -sol[:, 4] / sol[:, 0]
    rhs[:] = 0
    rhs[:, 4] = 1
    sol = np.linalg.solve(M, rhs[..., None])[..., 0]
    ir = sol[:, n]
    return loop_gain(tv, (1 - ir) / ir)


def step_model(p: dict, CF, CS, CL, t) -> np.ndarray:
    """Output of the half circuit (V per V of input) to a step of its input, which reaches the gate through CS: the closed
    loop's response, from the state space C x' = -G x - G K u, v = x + K u, K = C^-1 b (b: the input's coupling CS to the
    gate)."""
    G, C = _conductance_capacitance(p, CF, CS, CL)
    Ci = np.linalg.inv(C)
    b = np.zeros(4)
    b[0] = CS
    K = Ci @ b
    system = signal.lti(-Ci @ G, (-Ci @ G @ K).reshape(-1, 1), np.array([[0.0, 0.0, 1.0, 0.0]]), [[K[2]]])
    return system.step(T=np.asarray(t, dtype=float))[1]


NOISE_SOURCES = {"M1": ("x", None), "M2": ("x", None), "M3": ("x", "o"), "M4": ("o", "y"), "M5": ("y", None)}


def noise_model(p: dict, CF, CS, CL, freq, fmin: float = 1e6) -> dict:
    """The differential output noise of the small-signal circuit: the channel current of each device (thermal density
    `sth`, flicker `sfl`/f, from the lookups) times its transfer function to the output, both halves in power. Returns
    the frequency vector, the density (V/sqrt(Hz)) and `by_device`: the density of each device's pair."""
    G, C = _conductance_capacitance(p, CF, CS, CL)
    freq = np.asarray(freq, dtype=float)
    Y = G[None] + 2j * np.pi * freq[:, None, None] * C[None]
    z = np.linalg.inv(Y)[:, 2, :]  # output voltage per unit current injected at each node
    index = {"x": 1, "o": 2, "y": 3}
    by_device, thermal, flicker = {}, {}, {}
    for role, (a, b) in NOISE_SOURCES.items():
        h2 = 2 * np.abs(z[:, index[a]] - (z[:, index[b]] if b else 0)) ** 2
        thermal[role], flicker[role] = h2 * p[role]["sth"], h2 * p[role]["sfl"] / freq
        by_device[role] = thermal[role] + flicker[role]
    total = sum(by_device.values())
    return {"f": freq, "onoise": np.sqrt(total), "by_device": {k: np.sqrt(v) for k, v in by_device.items()},
            "power_by_device": by_device, "power_thermal": thermal, "power_flicker": flicker}


def integrate_power(f, power, fmin: float = 1e6) -> float:
    """rms value (V) of a noise power density in V^2/Hz above fmin, trapezoid on the points like `integrate_noise`."""
    _, running = integrate_noise(f, np.sqrt(power), fmin)
    return float(running[-1])


def analyze(s: Spec, d: dict, p: dict, points: int = 40) -> dict:
    """The small-signal analysis of a sized design (`d` from `size`, `p` = `predict(...)["devices"]`): the loop gain's plateau,
    unity-gain frequency and phase margin as ngspice's bench measures them, the settling time of the step response, and the
    integrated output noise from 1 MHz, with the contribution of each device. Same grids as the ngspice runs."""
    CF, CS, CL = d["CF"], d["CS"], d["CL"]
    f = np.logspace(3, 11, 8 * points + 1)
    T = loop_gain_model(p, CF, CS, CL, f)
    fu, pm = unity_crossing(f, T)
    t = np.arange(0, 30e-9, 5e-12)
    y = -step_model(p, CF, CS, CL, t)
    r = settling_time(t, y, 0.0, s.ed)
    fn = np.logspace(6, 11, 5 * points + 1)
    nz = noise_model(p, CF, CS, CL, fn)
    return {"f": f, "T": T, "T0": float(np.max(np.abs(T))), "fu": fu, "pm": pm, "t": t, "step": y, "ts": r["ts"], "final": r["final"],
            "fn": fn, "onoise": nz["onoise"], "noise": integrate_power(fn, nz["onoise"] ** 2),
            "noise_by_device": {k: integrate_power(fn, v) for k, v in nz["power_by_device"].items()},
            "thermal_by_device": {k: integrate_power(fn, v) for k, v in nz["power_thermal"].items()},
            "flicker_by_device": {k: integrate_power(fn, v) for k, v in nz["power_flicker"].items()}}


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





def plain_ticks(ax, axis: str, ticks) -> None:
    """Plain decimal tick labels at `ticks` on a logarithmic axis (matplotlib's default is 10^n notation)."""
    from matplotlib import ticker

    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(ticker.FixedLocator(ticks))
    target.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    target.set_minor_formatter(ticker.NullFormatter())
