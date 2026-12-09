"""IHP SG13G2 as the examples use it: its MOS devices, their lookup tables and netlist lines.

    from bookkit import tech
    nch = tech.device("sg13_lv_nmos")                    # a mosplot.lookup.Device, tt, 27 C
    jd = nch.lookup("ID_W", GM_ID=15, L=0.13e-6)         # VDS defaults to half the supply
    line = nch.instance("M1", "out", "in", "0", "0", W=42e-6, L=0.13e-6)

Everything is in SI units. The tables hold a device 40 um wide in 20 fingers of 2 um, the
finger width of the book's Appendix 3; `Mos.fingers` partitions a width the same way.
"""

from __future__ import annotations

import functools
import os

from mosplot.lookup import Device
from mosplot.table import load_lookup_table

# Folders searched for tables, in order: GMID_LUTS names them separated by ":" (the first with the file wins)
LUTS = os.environ.get("GMID_LUTS", os.path.expanduser("~/work/gmid_luts"))
FINGER_WIDTH = 2e-6
MAX_FINGER_WIDTH = 10e-6  # of the PDK's models and PCells

kB = 1.380649e-23
q = 1.602176634e-19

# family: (corner library of the PDK, nominal supply)
FAMILIES = {
    "lv": ("cornerMOSlv.lib", 1.2),
    "hv": ("cornerMOShv.lib", 3.3),
}
# device: (family, subcircuit of the PDK, rfmode, shortest L, narrowest W of a finger,
#          A_VT in V m and A_beta in m of ONE device: the standard deviation of its threshold
#          voltage is A_VT / sqrt(W L), from sg13g2_mos{lv,hv}_mismatch.lib; a pair's
#          difference has sqrt(2) times that)
DEVICES = {
    "sg13_lv_nmos": ("lv", "sg13_lv_nmos", 0, 0.13e-6, 0.15e-6, 3.9e-9, 0.5e-8),
    "sg13_lv_pmos": ("lv", "sg13_lv_pmos", 0, 0.13e-6, 0.15e-6, 2.2e-9, 0.33e-8),
    "sg13_hv_nmos": ("hv", "sg13_hv_nmos", 0, 0.45e-6, 0.30e-6, 7.0e-9, 0.5e-8),
    "sg13_hv_pmos": ("hv", "sg13_hv_pmos", 0, 0.40e-6, 0.30e-6, 4.5e-9, 0.4e-8),
    "sg13_lv_rf_nmos": ("lv", "sg13_lv_nmos", 1, 0.13e-6, 0.15e-6, 3.9e-9, 0.5e-8),
    "sg13_lv_rf_pmos": ("lv", "sg13_lv_pmos", 1, 0.13e-6, 0.15e-6, 2.2e-9, 0.33e-8),
    "sg13_hv_rf_nmos": ("hv", "sg13_hv_nmos", 1, 0.45e-6, 0.30e-6, 7.0e-9, 0.5e-8),
    "sg13_hv_rf_pmos": ("hv", "sg13_hv_pmos", 1, 0.40e-6, 0.30e-6, 4.5e-9, 0.4e-8),
}
STANDARD = [name for name in DEVICES if "_rf_" not in name]
RF = [name for name in DEVICES if "_rf_" in name]
# Tables exist for every corner at -40, 27 and 125 C (standard devices), and for tt at 27 C,
# ss at 125 C and ff at -40 C (RF devices)
CORNERS = ["tt", "ss", "ff", "sf", "fs"]
TEMPERATURES = [27, -40, 125]


def temperature_label(temperature):
    return f"{temperature}C" if temperature >= 0 else f"minus{-temperature}C"


def use_extra_tables(name):
    """Adds the folder `gmid_luts_extra/<name>`, beside the main table folder, to the folders searched
    for tables, and returns it: the tables an example needs beyond the kit's (other lengths,
    temperatures), built with the generator's --lengths, --pairs and --tag."""
    global LUTS
    main = LUTS.split(os.pathsep)[0].rstrip("/\\")
    folder = os.path.join(os.path.dirname(main), "gmid_luts_extra", name)
    if folder not in LUTS.split(os.pathsep):
        LUTS = os.pathsep.join([LUTS, folder])
    return folder


@functools.lru_cache(maxsize=4)
def _table(path):
    return load_lookup_table(path)


class Mos(Device):
    """A device of the kit at one corner and temperature: lookups, and its lines in a netlist.

    Besides `Device`'s: vdd (nominal supply of its family), family, subckt, rfmode, corner,
    temperature (C), lmin, wmin, avt and abeta (mismatch of one device, see DEVICES).
    """

    def __init__(self, name, corner="tt", temperature=27, tag=""):
        family, subckt, rfmode, lmin, wmin, avt, abeta = DEVICES[name]
        self.family, self.subckt, self.rfmode, self.lmin, self.wmin = family, subckt, rfmode, lmin, wmin
        self.avt, self.abeta = avt, abeta
        self.corner, self.temperature = corner, temperature
        self.library, self.vdd = FAMILIES[family]
        file_family = f"{family}_rf" if rfmode else family
        file = f"sg13g2_{file_family}_{corner}_{temperature_label(temperature)}{'_' + tag if tag else ''}.npz"
        paths = [os.path.join(folder, file) for folder in LUTS.split(os.pathsep) if folder]
        path = next((p for p in paths if os.path.exists(p)), None)
        if path is None:
            raise FileNotFoundError(f"no lookup table {file} in {LUTS}: build it with examples/lookup_table_generator/ihp_sg13g2")
        super().__init__(_table(path), name, vds_default=self.vdd / 2)

    @property
    def lib(self):
        """The netlist line that loads this device's models at its corner."""
        return f".lib {self.library} mos_{self.corner}"

    def fingers(self, W):
        """Number of fingers of a device W wide: an even number of fingers nearest to 2 um each,
        as in the tables (every drain between two gates); one finger below 3 um."""
        return 1 if W < 1.5 * FINGER_WIDTH else 2 * max(1, round(W / (2 * FINGER_WIDTH)))

    def sigma_vt(self, W, L):
        """Standard deviation (V) of the threshold-voltage difference of two devices of this size
        side by side: sqrt(2) A_VT / sqrt(W L), the Pelgrom model of the book's Section 4.3.1."""
        return 2 ** 0.5 * self.avt / (W * L) ** 0.5

    def sigma_beta(self, W, L):
        """Relative standard deviation of the current-factor difference of two such devices."""
        return 2 ** 0.5 * self.abeta / (W * L) ** 0.5

    def instance(self, name, d, g, s, b, W, L, m=1, ng=None):
        """Netlist line of a transistor X<name>; `probe(name)` names its operating point."""
        ng = self.fingers(W) if ng is None else ng
        rf = " rfmode=1" if self.rfmode else ""
        return f"X{name} {d} {g} {s} {b} {self.subckt} w={W * 1e6:.6g}u l={L * 1e6:.6g}u ng={ng} m={m}{rf}"

    def probe(self, name):
        """The PSP device inside X<name>, for ngspice's @device[parameter]: @n.xm1.nsg13_lv_nmos[gm]."""
        return f"n.x{name.lower()}.n{self.subckt}"


@functools.lru_cache(maxsize=None)
def device(name, corner="tt", temperature=27, tag=""):
    """The device `name` (a key of DEVICES) with its lookup table of that corner and temperature
    (`tag`: of a table made with the generator's --tag)."""
    return Mos(name, corner, temperature, tag)


def libs(*devices):
    """The .lib lines that a netlist with these devices needs, each once."""
    lines = []
    for mos in devices:
        if mos.lib not in lines:
            lines.append(mos.lib)
    return lines


def header(*devices):
    """Lines that open a deck of these devices: the corner libraries they need and the
    temperature. The devices must share one corner and temperature."""
    conditions = {(mos.corner, mos.temperature) for mos in devices}
    if len(conditions) != 1:
        raise ValueError(f"the devices of a deck share one corner and temperature, not {sorted(conditions)}")
    ((_, temperature),) = conditions
    return [*libs(*devices), f".options TEMP = {temperature} TNOM = {temperature}"]
