"""The book's Chapter 2 physics for Examples 2.1 to 2.3: the charge sheet model (CSM), the basic
EKV model and the EKV parameter extraction of Appendix 1 (the book's XTRACT).

Equation numbers are the book's. Everything is in SI units (volts, amperes, metres).
"""

from __future__ import annotations

import numpy as np

K_B = 1.380649e-23
Q_E = 1.602176634e-19
EPS0 = 8.8541878128e-12


def thermal_voltage(temperature):
    """UT = kT/q."""
    return K_B * temperature / Q_E


# --- the charge sheet model, Section 2.1 ---------------------------------------------------------


class ChargeSheet:
    """The CSM of Section 2.1 for a long-channel n-channel transistor on a uniformly doped
    substrate. Defaults are the transistor of Figure 2.1: N = 1e17 cm^-3, tox = 5 nm,
    mu*Cox = 3.45e-4 A/V^2, flat-band voltage 0.6 V, T = 300 K, W/L = 1.

    `vg` below is the gate voltage of (2.7). The book does not say how it relates to the gate-source
    voltage of Figures 2.1 and 2.4; VG = VGS + VFB (`vg_of`) puts the crossing of drift and
    diffusion near 0.6 V as in Figure 2.1 and gives the EKV threshold of Example 2.2.
    """

    def __init__(self, temperature=300.0, doping_cm3=1e17, tox=5e-9, mu_cox=3.45e-4, vfb=0.6,
                 ni_cm3=1.45e10, w_over_l=1.0, eps_si=11.7, eps_ox=3.9):
        self.temperature = temperature
        self.ut = thermal_voltage(temperature)
        self.N = doping_cm3 * 1e6
        self.ni = ni_cm3 * 1e6
        self.tox = tox
        self.mu_cox = mu_cox
        self.vfb = vfb
        self.w_over_l = w_over_l
        self.cox = eps_ox * EPS0 / tox
        self.gamma = np.sqrt(2 * Q_E * eps_si * EPS0 * self.N) / self.cox  # (2.3)
        self.phi_b = self.ut * np.log(self.N / self.ni)  # (2.8)
        self.beta = mu_cox * w_over_l

    def vg_of(self, vgs):
        """The gate voltage of (2.7) for a gate-source voltage: VG = VGS + VFB."""
        return np.asarray(vgs, dtype=float) + self.vfb

    def psi_max(self, vg):
        """The surface potential with no mobile charge (the book's quadratic below Figure 2.2)."""
        g = self.gamma
        return (-g / 2 + np.sqrt((g / 2) ** 2 + np.asarray(vg, dtype=float))) ** 2

    def v_of_psi(self, psi, vg):
        """Non-equilibrium voltage V as an analytic function of the surface potential, the
        inverse of (2.7) given on page 53."""
        psi, vg = np.broadcast_arrays(np.asarray(psi, dtype=float), np.asarray(vg, dtype=float))
        inner = ((vg - psi) / self.gamma) ** 2 - psi
        with np.errstate(invalid="ignore", divide="ignore"):
            return -self.ut * np.log(inner / self.ut) + psi - 2 * self.phi_b

    def surface_potential(self, vg, v):
        """psi_S of (2.7) at gate voltage vg and channel voltage v (the book's surfpot):
        bisection of the monotonic Gauss equation between 0 and psi_max."""
        vg, v = np.broadcast_arrays(np.asarray(vg, dtype=float), np.asarray(v, dtype=float))
        low = np.zeros(vg.shape)
        high = self.psi_max(vg)
        for _ in range(110):
            mid = 0.5 * (low + high)
            arg = np.minimum((mid - 2 * self.phi_b - v) / self.ut, 700.0)
            f = self.gamma * np.sqrt(self.ut * np.exp(arg) + mid) + mid - vg
            above = f > 0
            high = np.where(above, mid, high)
            low = np.where(above, low, mid)
        return 0.5 * (low + high)

    def _drift(self, psi, vg):
        return -0.5 * psi ** 2 - 2 / 3 * self.gamma * psi ** 1.5 + vg * psi

    def _diffusion(self, psi):
        return self.ut * (psi + self.gamma * np.sqrt(psi))

    def currents(self, vgs, vds=None):
        """Drift, diffusion and total drain current (A), (2.4) and (2.5). `vds` None: saturated,
        the mobile charge at the drain being zero (psi_SD = psi_max), as in Figure 2.1."""
        vg = self.vg_of(vgs)
        psi_s = self.surface_potential(vg, 0.0)
        psi_d = self.psi_max(vg) if vds is None else self.surface_potential(vg, vds)
        drift = self.beta * (self._drift(psi_d, vg) - self._drift(psi_s, vg))
        diffusion = self.beta * (self._diffusion(psi_d) - self._diffusion(psi_s))
        return drift, diffusion, drift + diffusion


def gm_over_id(vgs, current):
    """gm/ID as the slope of the semilog plot of ID(VGS), (2.10)."""
    return np.gradient(np.log(current), vgs, edge_order=2)


# --- the basic EKV model, Section 2.2 and Appendix 1 ------------------------------------------


def vp_of_q(q, ut):
    """(A.1.2): pinch-off voltage of a source charge q (grounded source, saturated)."""
    return ut * (2 * (np.asarray(q, dtype=float) - 1) + np.log(q))


def i_of_q(q):
    """(A.1.1): normalized drain current."""
    q = np.asarray(q, dtype=float)
    return q ** 2 + q


def q_from_rho(rho):
    """(A.1.6): normalized charge from the normalized transconductance efficiency, (2.31)."""
    return 1.0 / np.asarray(rho, dtype=float) - 1.0


def ekv_curves(n, vt, i_s, ut, q=None):
    """ID(VGS) and gm/ID of the basic EKV model for charges q: (A.1.3), (A.1.4), (2.29)."""
    q = np.logspace(-4, 2, 400) if q is None else np.asarray(q, dtype=float)
    vgs = n * vp_of_q(q, ut) + vt
    current = i_s * i_of_q(q)
    return dict(q=q, vgs=vgs, id=current, gm_id=1.0 / (n * ut * (q + 1.0)))


def xtract(vgs, current, gm_id, ut, rho=0.6, gm_id_ref=None):
    """Port of the book's XTRACT2 (Section A.1.2): n, VT and IS of the basic EKV model from a
    saturated ID(VGS) and gm/ID(VGS) at constant VDS and VSB.

    1. n from the maximum M of gm/ID, (A.1.5).
    2. a reference point on the strong-inversion side of the maximum where gm/ID = rho*M (or
       the value `gm_id_ref`, as in Example 2.2): VGSo and IDo.
    3. qo from (A.1.6), VPo from (A.1.2), VT from (A.1.7), io from (A.1.1), IS from (A.1.8).
    Returns a dict with the parameters and the intermediate values.
    """
    vgs, current, gm_id = (np.asarray(a, dtype=float) for a in (vgs, current, gm_id))
    k = int(np.nanargmax(gm_id))
    m = gm_id[k]
    n = 1.0 / (m * ut)
    wanted = rho * m if gm_id_ref is None else float(gm_id_ref)
    rho = wanted / m
    v_s, g_s, i_s = vgs[k:], gm_id[k:], current[k:]
    below = np.nonzero(g_s <= wanted)[0]
    if len(below) == 0:
        raise ValueError(f"gm/ID does not fall to {wanted:g} S/A")
    j = int(below[0])
    if j == 0:
        raise ValueError("the reference point is at the maximum of gm/ID")
    t = (g_s[j - 1] - wanted) / (g_s[j - 1] - g_s[j])
    vgs_o = v_s[j - 1] + t * (v_s[j] - v_s[j - 1])
    id_o = float(np.exp(np.log(i_s[j - 1]) + t * (np.log(i_s[j]) - np.log(i_s[j - 1]))))
    q_o = float(q_from_rho(rho))
    vp_o = float(vp_of_q(q_o, ut))
    vt = vgs_o - n * vp_o
    i_o = float(i_of_q(q_o))
    return dict(n=n, vt=float(vt), i_s=id_o / i_o, rho=float(rho), gm_id_max=float(m), vgs_max=float(vgs[k]),
                vgs_o=float(vgs_o), id_o=id_o, gm_id_o=float(wanted), q_o=q_o, vp_o=vp_o, i_o=i_o)


def xtract_vds(vds, vgs, currents, gm_ids, ut, rho=0.6):
    """The book's XTRACT for a vector of drain voltages (Section A.1.3): one extraction per VDS
    and the derivatives of n, VT and ln(JS) with respect to VDS, which it returns as y(5) to
    y(10). `vds` is increasing and equally spaced; `currents` and `gm_ids` hold the saturated ID(VGS)
    and gm/ID(VGS) of each VDS in a row (the same VGS in every row, as in a table).

    Returns an array with one row per VDS: [VDS, n, VT, IS, dn/dVDS, dVT/dVDS, d ln(IS)/dVDS,
    d2n/dVDS2, d2VT/dVDS2, d2 ln(IS)/dVDS2]. The first derivative is the central difference
    (one-sided at the ends), the second one the same applied twice, with second-order accurate ends; the
    DIBL coefficient is -y(6) and the channel-length modulation shows in y(7).
    """
    vds = np.asarray(vds, dtype=float)
    p = [xtract(vgs, i, g, ut, rho=rho) for i, g in zip(currents, gm_ids)]
    n = np.array([x["n"] for x in p])
    vt = np.array([x["vt"] for x in p])
    ln_is = np.log([x["i_s"] for x in p])
    first = [np.gradient(a, vds, edge_order=2) for a in (n, vt, ln_is)]
    second = [np.gradient(d, vds, edge_order=2) for d in first]
    return np.column_stack([vds, n, vt, np.exp(ln_is), *first, *second])
