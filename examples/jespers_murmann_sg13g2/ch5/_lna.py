"""The balun LNA of Figure 5.19 for Examples 5.4 and 5.5: the book's sizing flow with lookups, and an ngspice testbench.

Sizing (Section 5.4.1): M2 (common source) is sized by its inversion level, M1 (common gate) by the condition
that its gain equals that of M2, the input match fixes ID1, and the noise factor is the sum of the book's four
contributions with the erratum of p. 192 (F = 1 + F1 + F2 + F3 + F4). Everything is an array operation, so a
sweep over gm/ID2 is one call.

ngspice (`Testbench`): the circuit of Figure 5.19 with its DC servo, the AC source with RS as a 50 ohm port,
S11 and gain from an AC analysis, the noise figure from a noise analysis with the source resistor as the
reference, and a transient with a Fourier analysis for the harmonics.
"""

from __future__ import annotations

import copy
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.interpolate import CubicSpline

from bookkit import spice, tech

VDD = 1.2
RS = 50.0
kB = 1.380649e-23
UNIT = 40e-6  # width of the cell the lookup tables describe: 20 fingers of 2 um
# Tolerances of the transient analyses. With reltol of 1e-5 or less the RF models' non-quasi-static states make ngspice's
# timestep collapse within the first picoseconds ("Timestep too small"); at 1e-4 every device runs, and the harmonics of
# the standard nMOS design are the same as at 1e-6 to 0.02 dB (checked in Example 5.5).
TRAN_OPTIONS = ".options reltol=1e-4 abstol=1e-12 vntol=1e-9"
CYCLES, SETTLE, SAMPLES = 16, 8, 256  # periods analysed, periods of settling, and samples per period of the harmonic analyses


# --- sizing ---------------------------------------------------------------------------------------------------

def gamma(mos, **at):
    """Thermal noise factor gamma = STH / (4 k T gm) at a bias point or an inversion level."""
    return mos.lookup("STH_GM", **at) / (4 * kB * mos.TEMP)


def cs_stage(mos, gm_id, L, vds):
    """M2 at an inversion level and VDS (pairwise arrays or scalars): the lookups of p. 268."""
    g, v = np.broadcast_arrays(np.asarray(gm_id, dtype=float), np.asarray(vds, dtype=float))
    at = dict(GM_ID=g, VDS=v, L=L)
    return dict(
        gm_id=g, vds=v, vgs=mos.lookup_vgs(**at), jd=mos.lookup("ID_W", **at),
        cgg_w=mos.lookup("CGG_W", **at), cgd_w=mos.lookup("CGD_W", **at), gds_id=mos.lookup("GDS_ID", **at),
        gam=gamma(mos, **at), ft=mos.lookup("GM_CGG", **at) / (2 * np.pi), vdsat=mos.lookup("VDSAT", **at),
    )


def cg_stage(mos, vgs2, vds1, vr1, a2, L):
    """M1 at VDS1 and VSB = VGS2 (arrays over the K design points): the gate-source voltage where the gain (5.17)
    equals |Av2|, by interpolation along VGS as the book does (the branch to the right of the gain's maximum)."""
    vgs2, vds1, vr1, a2 = (np.atleast_1d(np.asarray(x, dtype=float)) for x in np.broadcast_arrays(vgs2, vds1, vr1, a2))
    vg = mos.VGS
    on_grid = dict(VDS=vds1[:, None], VSB=vgs2[:, None], VGS=vg[None, :], L=L)
    gm, gmb, gds = (mos.lookup(name, **on_grid) for name in ("GM_W", "GMB_W", "GDS_W"))
    jd = mos.lookup("ID_W", **on_grid)
    a1 = (gm + gmb + gds) / (gds + jd / vr1[:, None])
    vgs1 = np.full(len(vgs2), np.nan)
    for k in range(len(vgs2)):
        curve = a1[k]
        if not np.any(np.isfinite(curve)):
            continue  # VDS1 outside the table: no headroom for M1
        start = int(np.nanargmax(curve))
        branch, volts = curve[start:], vg[start:]
        keep = np.concatenate(([True], branch[1:] < np.minimum.accumulate(branch)[:-1]))  # strictly falling part
        vgs1[k] = np.interp(a2[k], branch[keep][::-1], volts[keep][::-1], left=np.nan, right=np.nan)
    at = dict(VGS=vgs1, VDS=vds1, VSB=vgs2, L=L)
    return dict(
        vgs=vgs1, vds=vds1, jd=mos.lookup("ID_W", **at), gm_w=mos.lookup("GM_W", **at), gmb_w=mos.lookup("GMB_W", **at),
        gds_w=mos.lookup("GDS_W", **at), css_w=mos.lookup("CSS_W", **at), cgg_w=mos.lookup("CGG_W", **at), gam=gamma(mos, **at),
        ft=mos.lookup("GM_CGG", **at) / (2 * np.pi), gm_id=mos.lookup("GM_ID", **at), vdsat=mos.lookup("VDSAT", **at),
    )


def size(mos1, cs, L, vr1):
    """Everything in the book's sizing that does not depend on ID2: `cs` is M2's stage (`cs_stage`), `vr1` the
    voltage across R1. M2's drain resistor drops VR2 = VDD - VDS2; the gain of M2 is (5.16); M1 follows from the
    equal gains; the input match (5.18) gives ID1, R1, RB and W1."""
    vr1 = np.broadcast_to(np.asarray(vr1, dtype=float), np.shape(cs["vgs"]))
    vr2 = VDD - cs["vds"]
    a2 = cs["gm_id"] / (cs["gds_id"] + 1 / vr2)
    vds1 = VDD - vr1 - cs["vgs"]
    cg = cg_stage(mos1, cs["vgs"], vds1, vr1, a2, L)
    id1 = (1 / RS) / (1 / cs["vgs"] + a2 / vr1)
    w1 = id1 / cg["jd"]
    return dict(
        gm_id2=cs["gm_id"], vgs2=cs["vgs"], vds2=cs["vds"], vr2=vr2, jd2=cs["jd"], cgg_w2=cs["cgg_w"], cgd_w2=cs["cgd_w"],
        gds_id2=cs["gds_id"], gam2=cs["gam"], ft2=cs["ft"], vdsat2=cs["vdsat"], a2=a2, av=2 * a2,
        vr1=vr1, vds1=vds1, vgs1=cg["vgs"], jd1=cg["jd"], gam1=cg["gam"], ft1=cg["ft"], gm_id1=cg["gm_id"],
        vdsat1=cg["vdsat"], id1=id1, r1=vr1 / id1, rb=cs["vgs"] / id1, w1=w1, css1=w1 * cg["css_w"],
        cgg1=w1 * cg["cgg_w"], gm1=w1 * cg["gm_w"], gmb1=w1 * cg["gmb_w"], gds1=w1 * cg["gds_w"], vb=cg["vgs"] + cs["vgs"],
    )


def noise_factor(op, ratio):
    """The four contributions of p. 270 for ID2 = ratio * ID1 (arrays broadcast): F1 of the CG stage (ideally 0),
    F2 of the CS stage, F3 of R1 and R2, F4 of RB; F = 1 + F1 + F2 + F3 + F4 (erratum of p. 192)."""
    id2 = ratio * op["id1"]
    gm2, gds2, r2 = id2 * op["gm_id2"], id2 * op["gds_id2"], op["vr2"] / id2
    den = RS / 4 * op["av"] ** 2
    f1 = op["gam1"] * op["gm1"] * (op["r1"] - op["av"] * RS / 2) ** 2 / den
    f2 = op["gam2"] * gm2 * (r2 / (1 + gds2 * r2)) ** 2 / den
    f3 = (op["r1"] + r2) / den
    f4 = RS / op["rb"] + 0 * ratio
    total = 1 + f1 + f2 + f3 + f4
    return dict(f1=f1, f2=f2, f3=f3, f4=f4, F=total, NF=10 * np.log10(total), id2=id2, r2=r2)


def lf_noise(gm1, gmb1, gds1, gam1, gm2, gds2, gam2, r1, r2, rb):
    """The noise factor of Figure 5.19 at low frequency from its exact small-signal circuit, in place of the book's
    four formulas, which leave out the output conductances of M1 and M2. Unknowns are the voltages of vin, d1 and d2 (the
    gate and the bulk of M1 are at AC ground); every noise source is a current injected into the nodal equations and
    its transfer to the differential output comes from the inverse of the nodal matrix. Returns F1 + F2 (the
    transistors), F3 (R1, R2), F4 (RB), F, the gain from vin to vod, and `leak`: the share of M1's channel current
    that reaches vod (the transfer of that current from d1 to vin, over that of a current into d1 alone; 0 would be a
    perfect cancellation)."""
    gms1 = gm1 + gmb1
    y = np.array([[1 / RS + 1 / rb + gms1 + gds1, -gds1, 0.0],
                  [-(gms1 + gds1), 1 / r1 + gds1, 0.0],
                  [gm2, 0.0, 1 / r2 + gds2]])
    if not np.all(np.isfinite(y)):
        return dict(f12=np.nan, f3=np.nan, f4=np.nan, F=np.nan, av=np.nan, leak=np.nan)
    z = np.linalg.inv(y)
    t = z[1] - z[2]  # transfer of a current injected at node j to v(d1) - v(d2)
    den = t[0] ** 2 / RS  # the source resistor, per 4 k T
    f12 = (gam1 * gm1 * (t[0] - t[1]) ** 2 + gam2 * gm2 * t[2] ** 2) / den
    f3 = (t[1] ** 2 / r1 + t[2] ** 2 / r2) / den
    f4 = (t[0] ** 2 / rb) / den
    return dict(f12=f12, f3=f3, f4=f4, F=1 + f12 + f3 + f4, av=abs(-y[1, 0] / y[1, 1] + y[2, 0] / y[2, 2]),
                leak=abs(t[0] - t[1]) / abs(t[1]))


def ratio_for_nf(op, nf_db):
    """ID2/ID1 at which the noise figure is nf_db. F = A + B/ratio exactly (F1 and F4 do not depend on ID2, F2 and
    the R2 part of F3 are inversely proportional to it), so the ratio is B / (F - A); NaN where nf_db <= 10 log A,
    the floor that no current reaches."""
    f_one, f_two = noise_factor(op, 1.0)["F"], noise_factor(op, 2.0)["F"]
    b = 2 * (f_one - f_two)
    a = f_one - b
    f_wanted = 10 ** (np.asarray(nf_db, dtype=float) / 10)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(f_wanted > a, b / (f_wanted - a), np.nan), 10 * np.log10(a)


def second_stage(op, ratio):
    """ID2, W2, R2 and the capacitances of M2 for ID2 = ratio * ID1."""
    id2 = ratio * op["id1"]
    w2 = id2 / op["jd2"]
    return dict(id2=id2, w2=w2, r2=op["vr2"] / id2, cgg2=w2 * op["cgg_w2"], cgd2=w2 * op["cgd_w2"])


def input_cutoff(op, ratio, miller=False):
    """The book's f_cin (p. 272): the 3 dB frequency of Rin = RS/2 with Cin = Css1 + Cgg2, the Miller effect
    neglected; with `miller` the gate-drain capacitance of M2 counts (1 + |Av2|) times instead of once (it is
    inside Cgg2)."""
    s = second_stage(op, ratio)
    cin = op["css1"] + s["cgg2"] + (s["cgd2"] * op["a2"] if miller else 0.0)
    return 1 / (2 * np.pi * (RS / 2) * cin)


class Design:
    """One design point of the sizing as plain numbers: `d` holds `size`'s quantities (and ID2, W2, R2, the
    capacitances and the noise terms for the chosen ID2/ID1). Give `nf_db` (lookup noise figure at which ID2/ID1 is
    set) or `ratio`. `vds2` is VDD - VR1 by default (Example 5.4); Example 5.5 gives the VDS2 of the HD2 null."""

    def __init__(self, mos1, mos2, gm_id2, L, vr1, vds2=None, nf_db=None, ratio=None):
        self.mos1, self.mos2, self.L = mos1, mos2, L
        cs = cs_stage(mos2, np.atleast_1d(float(gm_id2)), L, VDD - vr1 if vds2 is None else vds2)
        self.op = size(mos1, cs, L, vr1)
        self.valid = bool(np.isfinite(self.op["vgs1"][0]))
        if ratio is None:
            ratio = float(ratio_for_nf(self.op, nf_db)[0][0])
        self.ratio = float(ratio)
        d = {key: float(np.ravel(value)[0]) for key, value in self.op.items()}
        second, noise = second_stage(self.op, self.ratio), noise_factor(self.op, self.ratio)
        d.update({key: float(np.ravel(value)[0]) for key, value in second.items()})
        d.update({key: float(np.ravel(noise[key])[0]) for key in ("f1", "f2", "f3", "f4", "F", "NF")})
        d["fcin"] = float(np.ravel(input_cutoff(self.op, self.ratio))[0])
        d["fcin_miller"] = float(np.ravel(input_cutoff(self.op, self.ratio, miller=True))[0])
        d["ratio"] = self.ratio
        d["itot"] = d["id1"] + d["id2"]
        d["headroom"] = d["vds1"] - d["vdsat1"]
        d["gm2"], d["gds2"] = d["id2"] * d["gm_id2"], d["id2"] * d["gds_id2"]
        lf = lf_noise(d["gm1"], d["gmb1"], d["gds1"], d["gam1"], d["gm2"], d["gds2"], d["gam2"], d["r1"], d["r2"], d["rb"])
        d.update(f12_lf=lf["f12"], f3_lf=lf["f3"], F_lf=lf["F"], NF_lf=10 * np.log10(lf["F"]), av_lf=lf["av"])
        self.d = d

    def __getitem__(self, key):
        return self.d[key]

    def with_ratio(self, ratio):
        return Design(self.mos1, self.mos2, self.d["gm_id2"], self.L, self.d["vr1"], vds2=self.d["vds2"], ratio=ratio)

    def testbench(self, servo="balance", polarity="n", gate_r=None, cell=UNIT, **options):
        return Testbench(self.mos1, self.mos2, self.op, 0, self.ratio, self.L, servo=servo, polarity=polarity, gate_r=gate_r, cell=cell, **options)

    def poly_gate_r(self, rsq):
        """Gate resistance of the two standard devices from the poly alone: ng fingers of width W/ng in parallel, each
        contacted at one end, Rsq Wf / (3 L) per finger (the distributed gate)."""
        return {name: rsq * (w / mos.fingers(w)) / (3 * self.L) / mos.fingers(w)
                for name, mos, w in (("1", self.mos1, self.d["w1"]), ("2", self.mos2, self.d["w2"])) if not mos.rfmode}


# --- the HD2 null of Example 5.5 -----------------------------------------------------------------------------

def hd2_terms(mos, L, vgs, vds, vr):
    """The first two coefficients of vds = a1 vgs + a2 vgs^2 + ... for a stage with load voltage drop vr (4.39, 4.40),
    from the derivatives of the table, per unit width so that the load conductance is JD / VR."""
    at = dict(VGS=vgs, VDS=vds, L=L)
    gm, gds, jd, gm2, gds2, x11 = (mos.lookup(name, **at) for name in ("GM_W", "GDS_W", "ID_W", "GM2_W", "GDS2_W", "X11_W"))
    y = jd / vr
    a1 = -gm / (y + gds)
    a2 = -(0.5 * gm2 + x11 * a1 + 0.5 * gds2 * a1 ** 2) / (y + gds)
    return a1, a2


def hd2_null(mos, gm_id, L, vds=None):
    """The loop of Example 5.5 (p. 276): for each gm/ID the VDS at which the load drop that nulls HD2, from (5.19) and
    (5.20), leaves exactly VDS across the transistor (VDD - VDS - U = 0), with VGS and |a1| there. Rows of
    [VDS, VGS, |a1|]; NaN where there is no such VDS in the range."""
    vds = np.arange(0.10, 1.0001, 0.01) if vds is None else np.asarray(vds, dtype=float)
    result = np.full((len(gm_id), 3), np.nan)
    for k, g in enumerate(gm_id):
        ugs = mos.lookup_vgs(GM_ID=g, VDS=vds, L=L)
        at = dict(VGS=ugs, VDS=vds, L=L)
        gm1, gds1, jd, gm2, gds2, x11 = (mos.lookup(name, **at) for name in ("GM_W", "GDS_W", "ID_W", "GM2_W", "GDS2_W", "X11_W"))
        with np.errstate(invalid="ignore", divide="ignore"):
            a1 = (x11 - np.sqrt(x11 ** 2 - gm2 * gds2)) / gds2  # |a1|: the root with the load below VDD
            u = jd / (gm1 / a1 - gds1)
            f = VDD - vds - u
        crossings = np.nonzero(np.isfinite(f[:-1]) & np.isfinite(f[1:]) & (np.sign(f[:-1]) != np.sign(f[1:])))[0]
        if len(crossings):
            i = crossings[0]
            t = f[i] / (f[i] - f[i + 1])
            result[k] = [vds[i] + t * (vds[i + 1] - vds[i]), ugs[i] + t * (ugs[i + 1] - ugs[i]), a1[i] + t * (a1[i + 1] - a1[i])]
    return result


# --- ngspice ----------------------------------------------------------------------------------------------------

def place(mos, name, d, g, s, b, W, L, cell=UNIT):
    """A transistor of width W. A standard device is drawn as one device of fingers near 2 um. An RF device is the
    PDK's RF cell (gate ring and guard ring, at most 40 gates), so a wide one is m cells of width `cell` (the tables'
    40 um: 20 fingers of 2 um)."""
    if not mos.rfmode:
        return mos.instance(name, d, g, s, b, W=W, L=L)
    m = cells(mos, W, cell)
    return mos.instance(name, d, g, s, b, W=W / m, L=L, m=m)


def cells(mos, W, cell=UNIT):
    """Number of cells `place` uses for a width W: m cells of width `cell` for an RF device, 1 otherwise."""
    return max(1, round(W / cell)) if mos.rfmode else 1


class Testbench:
    """The LNA of Figure 5.19 as a deck. `op` is `size` for one design point (index k), `ratio` = ID2/ID1.

    servo "balance": the gate of M1 is driven so that the differential output is zero at DC (the op-amp of the
    figure); "drop": so that R1 drops VR1 (the replica of Figure 5.24, where VR1 and VR2 differ). The loop is closed
    at DC and open at every AC frequency (1 G ohm and 1 F), as in the pattern of Example 3.1.

    `libdir` names a folder with a patched copy of the PDK's LV model files (`rf_model_variant`) to use in place of
    the PDK's; `linear_m1` replaces M1 (n-channel) by a controlled current source with M1's ID, gm, gmb and gds at the
    bias point, which leaves M2 as the only transistor with a nonlinear characteristic (for the distortion)."""

    def __init__(self, mos1, mos2, op, k, ratio, L, servo="balance", polarity="n", gate_r=None, cell=UNIT, libdir=None, linear_m1=False):
        self.mos1, self.mos2, self.L, self.servo, self.n, self.cell = mos1, mos2, L, servo, polarity == "n", cell
        self.libdir, self.linear_m1 = libdir, linear_m1
        pick = lambda key: float(np.ravel(op[key])[k] if np.ndim(op[key]) else op[key])
        self.d = {key: pick(key) for key in ("vgs1", "vgs2", "vds2", "vr1", "vr2", "r1", "rb", "id1", "w1", "gm_id2")}
        if linear_m1:
            self.d.update({key: pick(key) for key in ("vds1", "gm1", "gmb1", "gds1")})
        self.ratio = float(ratio)
        self.d["id2"] = self.ratio * self.d["id1"]
        self.d["r2"] = self.d["vr2"] / self.d["id2"]
        self.d["w2"] = self.d["id2"] / pick("jd2")
        # `gate_r`: ohms in series with the gate of M1 and of M2 ({"1": ..., "2": ...}). The standard model has no gate
        # resistance of its own, so a layout's is added here; RF models carry theirs and take none.
        self.rg = {name: float(r) for name, r in (gate_r or {}).items() if r}

    def _v(self, v):
        """A node voltage given as a magnitude measured from the source rail."""
        return v if self.n else VDD - v

    def scaled(self, r2=1.0):
        """A copy of this testbench with R2 multiplied by `r2` (VDD stays; the drop across R2 and VDS2 follow)."""
        other = copy.copy(self)
        other.d = dict(self.d, r2=self.d["r2"] * r2)
        return other

    def lines(self, source="DC 0 AC 1", cin=1.0, cfb=1.0, port=False):
        """The netlist. With `port`, ngspice's `sp` analysis drives it: port 1 replaces the source and RS, port 2 sits
        behind a DC-blocking capacitor on the drain of M2 with a 100 kohm reference impedance, so that it loads the
        circuit hardly at all (the analysis needs two ports)."""
        d, n = self.d, self.n
        load_rail, source_rail = ("vdd", "0") if n else ("0", "vdd")
        top = d["vgs1"] + d["vgs2"]
        target = "d2" if self.servo == "balance" else "tgt"
        head = tech.header(self.mos1, self.mos2)
        if self.libdir:
            head = [line.replace(".lib cornerMOSlv.lib", f".lib {self.libdir}/cornerMOSlv.lib") for line in head]
        if self.linear_m1:
            m1 = (f"BM1 d1 vin I = {d['id1']:.8g} + {d['gm1']:.8g}*(v(g1) - v(vin) - {d['vgs1']:.8g}) "
                  f"+ {d['gmb1']:.8g}*({d['vgs2']:.8g} - v(vin)) + {d['gds1']:.8g}*(v(d1) - v(vin) - {d['vds1']:.8g})")
        else:
            m1 = place(self.mos1, "M1", "d1", "g1i" if "1" in self.rg else "g1", "vin", source_rail, d["w1"], self.L, self.cell)
        drive = ([f"VP1 vsi 0 DC 0 portnum 1 z0 {RS:g}", "CP2 d2 p2 1", "VP2 p2 0 DC 0 portnum 2 z0 1e5"] if port
                 else [f"VS vs 0 {source}", f"RS vs vsi {RS:g}"])
        return [
            *head,
            f"VDD vdd 0 {VDD}",
            f"R1 {load_rail} d1 {d['r1']:.8g}",
            f"R2 {load_rail} d2 {d['r2']:.8g}",
            f"RB vin {source_rail} {d['rb']:.8g}",
            *([f"RGP1 g1 g1i {self.rg['1']:.6g}"] if "1" in self.rg else []),
            *([f"RGP2 vin g2i {self.rg['2']:.6g}"] if "2" in self.rg else []),
            m1,
            place(self.mos2, "M2", "d2", "g2i" if "2" in self.rg else "vin", source_rail, source_rail, d["w2"], self.L, self.cell),
            *drive,
            f"CIN vsi vin {cin:g}",
            f"VTGT tgt 0 {self._v(VDD - d['vr1']):.8g}",
            f"VREF vref 0 {self._v(top):.8g}",
            f".nodeset v(vin)={self._v(d['vgs2']):.6g} v(g1)={self._v(top):.6g} "
            f"v(d1)={self._v(VDD - d['vr1']):.6g} v(d2)={self._v(VDD - d['vr2']):.6g}",
            f"EFB fb vref d1 {target} 1000",
            "RFB fb g1 1G",
            f"CFB g1 0 {cfb:g}",
        ]

    def operating_point(self):
        m1 = [] if self.linear_m1 else spice.operating_point("M1", self.mos1)
        return ["op", *m1, *spice.operating_point("M2", self.mos2), "print v(d1) v(d2) v(vin) v(g1)"]


def _noise_pass(tag, name, fmin, fmax, points):
    return [f"noise v(d1,d2) VS dec {points} {fmin:g} {fmax:g}", f"setplot noise{tag}", f"write {name}_noise{tag}.raw inoise_spectrum onoise_spectrum"]


def small_signal(tb, name, fmin=1e6, fmax=3e10, points=40, breakdown=True):
    """The operating point, S11 and the gain (AC analysis with the 50 ohm source), and the noise figure with RS as the
    reference (noise analysis at the differential output): F = inoise^2 / (4 k T RS), inoise being the output
    noise divided by the gain from VS, so it counts the noise of RS itself once. With `breakdown`, two more runs
    with the resistors R1, R2 and then RB noiseless split F into 1 + (F1 + F2) + F3 + F4.
    Returns the printed values and the frequency vectors."""
    deck = [f"* {name}", *tb.lines(), ".control", *tb.operating_point(),
            f"ac dec {points} {fmin:g} {fmax:g}",
            "let s11 = 2*v(vin) - 1", "let vod = v(d1) - v(d2)", "let av = vod/v(vin)",
            f"write {name}_ac.raw s11 av vod v(vin) v(d1) v(d2)"]
    deck += _noise_pass(1, name, fmin, fmax, points)
    if breakdown:
        deck += ["alter R1 noisy=0", "alter R2 noisy=0", *_noise_pass(3, name, fmin, fmax, points),
                 "alter R1 noisy=1", "alter R2 noisy=1", "alter RB noisy=0", *_noise_pass(5, name, fmin, fmax, points)]
    deck += [".endc", ".end"]
    sim = spice.run(name, deck)
    ac = sim.raw(f"{name}_ac.raw")
    out = dict(sim=sim, f=ac["frequency"].real, s11=ac["s11"], av=ac["av"], vod=ac["vod"], vin=ac["v(vin)"], d1=ac["v(d1)"], d2=ac["v(d2)"])
    temperature = tb.mos2.TEMP
    nz = sim.raw(f"{name}_noise1.raw")
    out["fn"] = nz["frequency"].real
    out["F"] = nz["inoise_spectrum"].real ** 2 / (4 * kB * temperature * RS)
    out["NF"] = 10 * np.log10(out["F"])
    if breakdown:
        fb = sim.raw(f"{name}_noise3.raw")["inoise_spectrum"].real ** 2 / (4 * kB * temperature * RS)
        fc = sim.raw(f"{name}_noise5.raw")["inoise_spectrum"].real ** 2 / (4 * kB * temperature * RS)
        out["F3"] = out["F"] - fb          # R1 and R2
        out["F4"] = out["F"] - fc          # RB
        out["F12"] = out["F"] - 1 - out["F3"] - out["F4"]  # M1 and M2
    return out


def at_frequency(f, y, f0):
    """y at f0 by interpolation over log f (complex y: interpolate magnitude and unwrapped phase separately)."""
    f, y = np.asarray(f), np.asarray(y)
    if np.iscomplexobj(y):
        return np.interp(np.log(f0), np.log(f), np.abs(y)) * np.exp(1j * np.interp(np.log(f0), np.log(f), np.unwrap(np.angle(y))))
    return float(np.interp(np.log(f0), np.log(f), y))


def crossing(f, y, level, rising=True, start=None):
    """First frequency above `start` at which y crosses `level` upward (rising) or downward, linear in log f."""
    f, y = np.asarray(f), np.asarray(y)
    lo = 0 if start is None else int(np.searchsorted(f, start))
    for i in range(lo, len(f) - 1):
        a, b = y[i] - level, y[i + 1] - level
        if (a < 0 <= b) if rising else (a >= 0 > b):
            t = a / (a - b)
            return float(np.exp(np.log(f[i]) + t * (np.log(f[i + 1]) - np.log(f[i]))))
    return float("nan")


def harmonics(t, y, f0, cycles, samples=SAMPLES, harmonics_wanted=(1, 2, 3)):
    """Amplitudes of the harmonics of y(t) over the last `cycles` periods (coherent: an integer number of them),
    after a cubic-spline resampling onto a uniform grid of `samples` per period."""
    period = 1 / f0
    t_end = t[-1]
    grid = t_end - cycles * period + np.arange(cycles * samples) * period / samples
    uniform = CubicSpline(t, y)(grid)
    spectrum = np.fft.rfft(uniform) / (cycles * samples) * 2
    return {h: abs(spectrum[h * cycles]) for h in harmonics_wanted}, abs(np.mean(uniform))


def transient_harmonics(tb, name, pin_dbm, f0=1e8, cycles=CYCLES, settle=SETTLE, samples=SAMPLES, options=TRAN_OPTIONS):
    """One tone of available source power pin_dbm at f0 (vin amplitude sqrt(8 RS P)/2 when matched): the amplitudes of
    the first three harmonics of the differential output, and of vin."""
    amp = np.sqrt(8 * RS * 1e-3 * 10 ** (pin_dbm / 10))
    period = 1 / f0
    # 1 F capacitors make the transient's step control collapse (their charge dwarfs every rounding error): 1 uF
    # and 100 uF keep the time constants (150 us, 1e5 s) far above the run (a few hundred ns)
    deck = [f"* {name}", *tb.lines(source=f"DC 0 SIN(0 {amp:.10g} {f0:g})", cin=1e-6, cfb=1e-4),
            options,
            ".control", "op",
            f"tran {period / samples:.6g} {(cycles + settle) * period:.6g} 0 {period / (2 * samples):.6g}",
            "let vod = v(d1) - v(d2)", f"write {name}.raw vod v(vin) v(d1) v(d2)", ".endc", ".end"]
    sim = spice.run(name, deck)
    r = sim.raw(f"{name}.raw")
    t = r["time"].real
    out, dc = harmonics(t, r["vod"].real, f0, cycles, samples)
    vin, _ = harmonics(t, r["v(vin)"].real, f0, cycles, samples)
    return dict(pin=pin_dbm, vs=amp, vod=out, vin=vin, dc=dc)


def run_parallel(jobs, workers=2):
    """Runs callables in a few threads (each starts one ngspice process); results in order. Exceptions come back as
    the exception object."""
    def safe(job):
        try:
            return job()
        except Exception as error:  # noqa: BLE001 - a failed corner of a sweep is data, reported by the caller
            return error
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(safe, jobs))


def scan(mos1, mos2, op, ratios, L, servo, name, freqs=(1e9, 2.4e9), polarity="n", fmin=1e8, fmax=1e10, points=12):
    """The noise figure (ngspice, RS as the reference) at `freqs` for every design point of `op` (gm/ID2 values) and
    every ID2/ID1 in `ratios`: an array (K, N, len(freqs)). Points with no design (M1 without headroom) or without
    an ngspice solution are NaN."""
    K, N = len(np.atleast_1d(op["gm_id2"])), len(ratios)
    jobs, index = [], []
    for k in range(K):
        if not np.isfinite(np.ravel(op["vgs1"])[k]):
            continue
        for j, ratio in enumerate(ratios):
            tb = Testbench(mos1, mos2, op, k, ratio, L, servo=servo, polarity=polarity)
            jobs.append(lambda tb=tb, tag=f"{name}_{k}_{j}": small_signal(tb, tag, fmin=fmin, fmax=fmax, points=points, breakdown=False))
            index.append((k, j))
    nf = np.full((K, N, len(freqs)), np.nan)
    for (k, j), result in zip(index, run_parallel(jobs)):
        if not isinstance(result, Exception):
            nf[k, j] = [at_frequency(result["fn"], result["NF"], f) for f in freqs]
    return nf


def band(f, y, level, around):
    """The two frequencies at which y crosses `level` on either side of `around` (a frequency where y is below it):
    the lower one downward in frequency, the upper one upward; NaN where y never crosses."""
    f, y = np.asarray(f), np.asarray(y)
    start = int(np.searchsorted(f, around))
    upper = crossing(f, y, level, rising=True, start=f[min(start, len(f) - 1)])
    lower = float("nan")
    for i in range(start, 0, -1):
        if y[i - 1] >= level > y[i]:
            t = (y[i - 1] - level) / (y[i - 1] - y[i])
            lower = float(np.exp(np.log(f[i - 1]) + t * (np.log(f[i]) - np.log(f[i - 1]))))
            break
    return lower, upper


def gate_resistance(mos, W, L, vgs, vds, name, f=1e9, polarity="n", cell=UNIT):
    """Re(Z) looking into the gate of one transistor of width W (drain and source at AC ground, biased at vgs and
    vds) at frequency f, from an AC analysis with a 1 A current source at the gate: what the model contributes as gate
    resistance, with the layout `place` draws."""
    n = polarity == "n"
    source = 0.0 if n else VDD
    sign = 1 if n else -1
    deck = [
        f"* {name}", *tech.header(mos),
        f"VD d 0 {source + sign * vds:.6g}", f"VS s 0 {source:g}", f"VGB gb 0 {source + sign * vgs:.6g}",
        "RGB gb g 1G", "IAC 0 g DC 0 AC 1",
        place(mos, "M1", "d", "g", "s", "s", W, L, cell),
        ".control", "op", f"ac lin 1 {f:g} {f:g}", "let rg = real(v(g))", "print rg", ".endc", ".end",
    ]
    return spice.run(name, deck)["rg"]


# --- summaries and checks shared by the two examples ------------------------------------------------------------

def noise_summary(res, level, f_app=2.4e9):
    """The numbers of a `small_signal` run that the text quotes: the minimum of NF and its frequency, the band in which
    NF stays below `level` (its two edges), NF at 1 GHz and at `f_app`, S11 at `f_app` and the gain at the minimum."""
    fn, nf = res["fn"], res["NF"]
    i = int(np.argmin(nf))
    lo, hi = band(fn, nf, level, fn[i])
    return dict(nf_min=float(nf[i]), f_min=float(fn[i]), lo=lo, hi=hi, nf_1g=at_frequency(fn, nf, 1e9),
                nf_app=at_frequency(fn, nf, f_app), s11_app=20 * np.log10(abs(at_frequency(res["f"], res["s11"], f_app))),
                av_min=abs(at_frequency(res["f"], res["av"], fn[i])))


def sp_s11(tb, name, fmin=1e6, fmax=3e10, points=40):
    """S11 of the testbench from ngspice's `sp` analysis (frequencies, complex S11): a check of the AC analysis's
    2 v(vin)/vs - 1."""
    deck = [f"* {name}", *tb.lines(port=True), ".control", "op", f"sp dec {points} {fmin:g} {fmax:g}",
            f"write {name}_sp.raw S_1_1", ".endc", ".end"]
    sp = spice.run(name, deck).raw(f"{name}_sp.raw")
    return sp["frequency"].real, sp["s_1_1"]


def dbm(amplitude, rref):
    """Power in dBm of a sine of peak value `amplitude` volts across `rref` ohms."""
    return 10 * np.log10(np.maximum(np.asarray(amplitude, dtype=float), 1e-30) ** 2 / (2 * rref) / 1e-3)


def power_sweep(tb, name, pins, f0=1e8, cycles=CYCLES, settle=SETTLE, samples=SAMPLES):
    """`transient_harmonics` at every input power of `pins` (dBm), two ngspice runs at a time. Returns the arrays of the
    first three harmonic amplitudes of the differential output (h1, h2, h3), of the fundamental at vin and the DC value."""
    results = run_parallel([(lambda p=p, k=k: transient_harmonics(tb, f"{name}_{k}", p, f0, cycles, settle, samples))
                            for k, p in enumerate(pins)])
    for result in results:
        if isinstance(result, Exception):
            raise result
    column = lambda get: np.array([get(r) for r in results])
    return dict(pin=np.array(pins, dtype=float), h1=column(lambda r: r["vod"][1]), h2=column(lambda r: r["vod"][2]),
                h3=column(lambda r: r["vod"][3]), vin1=column(lambda r: r["vin"][1]), dc=column(lambda r: r["dc"]))


def compression_point(pin, gain_db, drop=1.0, reference=2):
    """Input power at which the gain (dB) has fallen by `drop` dB from its small-signal value (the mean over the
    `reference` lowest powers), by linear interpolation between the powers of the sweep; NaN if it never does."""
    pin, gain_db = np.asarray(pin, dtype=float), np.asarray(gain_db, dtype=float)
    low = np.mean(gain_db[:reference])
    below = np.nonzero(gain_db <= low - drop)[0]
    if not len(below) or below[0] == 0:
        return float("nan")
    i = below[0]
    return float(np.interp(low - drop, [gain_db[i], gain_db[i - 1]], [pin[i], pin[i - 1]]))


def hd2_trim(tb, name, pin_dbm, f0=1e8, coarse=None, fine=0.005, **kw):
    """HD2 of the LNA at input power pin_dbm for R2 scaled by kappa: on a coarse grid (0.90 to 1.06 in steps of 0.02), then
    in steps of `fine` within 0.02 of its lowest value. Near a null, the amplitude ratio h of the second harmonic to the
    fundamental follows h^2 = a^2 (kappa - k0)^2 + b^2: a part that R2 cancels (linear in kappa) and a quadrature remainder b
    that it cannot. A parabola through h^2 of the five points around the lowest one gives k0, the R2 of the lowest HD2, and
    b, the HD2 there. Returns a dict: `kappa` and `hd2` (dBc) of the runs, `k0`, `floor` (dBc at k0; -inf where b vanishes
    within the fit's resolution) and the slope `a` (per unit of kappa)."""
    coarse = np.round(np.arange(0.90, 1.0601, 0.02), 4) if coarse is None else np.asarray(coarse, dtype=float)

    def run(kappas, tag):
        runs = run_parallel([(lambda k=k: transient_harmonics(tb.scaled(k), f"{name}_{tag}{int(round(k * 1000))}", pin_dbm, f0, **kw)) for k in kappas])
        return np.array([r["vod"][2] / r["vod"][1] if not isinstance(r, Exception) else np.nan for r in runs])

    h = run(coarse, "c")
    best = coarse[int(np.nanargmin(h))]
    near = np.round(np.arange(best - 0.02, best + 0.02001, fine), 4)
    near = near[~np.isin(near, coarse)]
    kappa = np.concatenate([coarse, near])
    h = np.concatenate([h, run(near, "f")])
    order = np.argsort(kappa)
    kappa, h = kappa[order], h[order]
    i = int(np.nanargmin(h))
    window = slice(max(i - 2, 0), i + 3)
    p2, p1, p0 = np.polyfit(kappa[window], h[window] ** 2, 2)
    k0 = -p1 / (2 * p2) if p2 > 0 else float("nan")
    if not (kappa[window][0] <= k0 <= kappa[window][-1]):  # no minimum inside the window: keep the lowest run
        k0, b2 = kappa[i], h[i] ** 2
    else:
        b2 = p0 - p1 ** 2 / (4 * p2)
    floor = 10 * np.log10(b2) if b2 > 0 else float("-inf")
    return dict(kappa=kappa, hd2=20 * np.log10(h), k0=float(k0), floor=float(floor), slope=float(np.sqrt(max(p2, 0.0))))


def stage_harmonics(mos, W, L, vgs, vds, r2, amp, name, f0=1e8, cycles=CYCLES, settle=SETTLE, samples=SAMPLES, options=TRAN_OPTIONS):
    """M2 alone: an n-channel common-source stage with the drain resistor r2 and an ideal sine of peak `amp` volts at
    the gate, biased at `vgs`. The resistor's supply is set (two corrections from the operating point) so that VDS is
    `vds` at DC whatever r2. Returns the amplitudes of the first three harmonics of the drain voltage."""
    def deck(supply, analysis):
        return [f"* {name}", *tech.header(mos), f"VSUP sup 0 {supply:.10g}", f"R2 sup d {r2:.8g}",
                f"VG g 0 SIN({vgs:.10g} {amp:.10g} {f0:g})", place(mos, "M2", "d", "g", "0", "0", W, L),
                options, ".control", "op",
                *spice.operating_point("M2", mos, ["id", "vds", "gds"]), *analysis, ".endc", ".end"]
    supply = vds + r2 * W * mos.lookup("ID_W", VGS=vgs, VDS=vds, L=L)
    for step in range(2):
        sim = spice.run(f"{name}_bias{step}", deck(supply, []))
        supply += (vds - sim["m2_vds"]) * (1 + r2 * sim["m2_gds"])
    period = 1 / f0
    analysis = [f"tran {period / samples:.6g} {(cycles + settle) * period:.6g} 0 {period / (2 * samples):.6g}",
                f"write {name}.raw v(d) v(g)"]
    sim = spice.run(name, deck(supply, analysis))
    raw = sim.raw(f"{name}.raw")
    out, dc = harmonics(raw["time"].real, raw["v(d)"].real, f0, cycles, samples)
    return dict(h=out, dc=dc, vds=sim["m2_vds"], id=sim["m2_id"])


# --- the RF model's effects, one group at a time ------------------------------------------------------------------

RF_EFFECTS = {
    "gate resistance": ("rshg", "rgo"),
    "non-quasi-static model": ("swnqs",),
    "substrate and junction resistances": ("rbulko", "rwello", "rjunso", "rjundo"),
    "capacitance parameters": ("cfrw", "dlq", "dwq"),
}


def rf_model_variant(tag, remove=()):
    """A copy of the PDK's LV model files in out/sim/<tag>/ in which the groups of `RF_EFFECTS` named in `remove` are
    switched off in the n-channel RF card: the resistances and the NQS switch are set to zero, the capacitance
    parameters (CFRW, DLQ, DWQ) to the expressions of the standard card. Returns the folder for `Testbench(libdir=)`."""
    source = os.path.join(os.environ["PDK_ROOT"], os.environ.get("PDK", "ihp-sg13g2"), "libs.tech", "ngspice", "models")
    folder = os.path.join(spice.SIM, tag)
    os.makedirs(folder, exist_ok=True)
    for file in sorted(os.listdir(source)):
        if "moslv" in file or file == "cornerMOSlv.lib":
            text = open(os.path.join(source, file)).read()
            text = re.sub(r"\.include\s+(sg13g2_moslv_\w+\.lib)", lambda m: f".include {folder}/{m.group(1)}", text)
            if file == "sg13g2_moslv_parm.lib":
                text = _patch_rf_card(text, remove)
            open(os.path.join(folder, file), "w").write(text)
    return folder


def _patch_rf_card(text, remove):
    start = text.index(".model sg13g2_lv_nmos_psp_rf")
    end = text.index(".model", start + 10)
    standard = text[text.index(".model sg13g2_lv_nmos_psp "):start]
    card = text[start:end]
    value = lambda name, where: re.search(rf"\b{name}\s*=\s*('[^']*'|[^\s']+)", where).group(1)
    for group in remove:
        for name in RF_EFFECTS[group]:
            new = value(name, standard) if group == "capacitance parameters" else "0"
            card, count = re.subn(rf"\b{name}\s*=\s*(?:'[^']*'|[^\s']+)", f"{name} = {new}", card)
            if count != 1:
                raise ValueError(f"the RF card has {count} entries of {name}")
    return text[:start] + card + text[end:]
