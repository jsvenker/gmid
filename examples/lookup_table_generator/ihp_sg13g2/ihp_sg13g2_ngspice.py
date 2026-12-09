"""Lookup tables for IHP SG13G2 (PDK ihp-sg13g2), ngspice with the PDK's PSP 103.6 models.

One table per device family, process corner and temperature, holding the family's NMOS and
PMOS under their PDK names:

    sg13g2_lv_<corner>_<temperature>.npz   sg13_lv_nmos, sg13_lv_pmos   1.2 V core devices
    sg13g2_hv_<corner>_<temperature>.npz   sg13_hv_nmos, sg13_hv_pmos   3.3 V I/O devices

Corners tt, ss, ff, sf and fs (the mos_<corner> sections of cornerMOSlv.lib and cornerMOShv.lib),
temperatures 27, -40 and 125 C (27C, minus40C, 125C in the names). A table that exists is
skipped, and each is written under a temporary name first, so a stopped run continues where
it stopped.

Run it where ngspice and the PDK are, e.g. in the IIC-OSIC-TOOLS container, whose ngspice
loads the PSP models (OSDI) through the PDK's .spiceinit:

    PYTHONPATH=/foss/designs/mosplot/src python3 ihp_sg13g2_ngspice.py --out /foss/designs/gmid_luts

Each device is 5 um wide with one finger, the subcircuit computing its source and drain
areas; every quantity that scales with width is per 5 um. cgg, cgs and cgd include the
overlap capacitances, cdd the drain overlap and junction capacitances.
"""

import argparse
import os
import time

from mosplot.lookup_table_generator import LookupTableGenerator, TransistorSweep
from mosplot.lookup_table_generator.simulators import NgspiceSimulator

MODELS = os.path.join(os.environ.get("PDK_ROOT", "/foss/pdks"), "ihp-sg13g2", "libs.tech", "ngspice", "models")

WIDTH = 5e-6

# PSP has no vdssat (BSIM4's); weff is constant, so it lands in the device parameters
PARAMETERS = ["id", "weff", "vth", "vdsat", "gm", "gmbs", "gds", "cgg", "cgs", "cbg", "cgd", "cdd"]

CORNERS = ["tt", "ss", "ff", "sf", "fs"]
TEMPERATURES = [27, -40, 125]


def _um(*values):
    return [value * 1e-6 for value in values]


LV_LENGTHS = _um(0.13, 0.15, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3, 5, 10)
HV_LENGTHS = _um(0.45, 0.5, 0.6, 0.7, 0.8, 1, 1.2, 1.5, 2, 3, 5, 10)

# Lengths over the model cards' ranges (LV from 0.13 um, HV NMOS from 0.45 um and PMOS from 0.4 um,
# all to 10 um). Voltages: LV to the 1.5 V of its model card, HV to 3.6 V, its 3.3 V supply plus
# 10 %. With 10 mV steps in VGS, the current interpolates within about 1 % in weak inversion.
FAMILIES = {
    "lv": {
        "lib": "cornerMOSlv.lib",
        "devices": {"sg13_lv_nmos": ("nmos", LV_LENGTHS), "sg13_lv_pmos": ("pmos", LV_LENGTHS)},
        "vmax": 1.5, "vgs_step": 0.01, "vds_step": 0.02, "vbs_max": 1.2, "vbs_step": 0.2,
    },
    "hv": {
        "lib": "cornerMOShv.lib",
        "devices": {"sg13_hv_nmos": ("nmos", HV_LENGTHS), "sg13_hv_pmos": ("pmos", _um(0.4) + HV_LENGTHS)},
        "vmax": 3.6, "vgs_step": 0.01, "vds_step": 0.05, "vbs_max": 3.0, "vbs_step": 0.3,
    },
}


def transistor_sweep(mos_type, lengths, family):
    """VGS and VDS from 0 to vmax, VBS reverse bias from 0 to vbs_max; PMOS with the signs turned."""
    s = 1 if mos_type == "nmos" else -1
    return TransistorSweep(
        mos_type=mos_type,
        vgs=(0.0, s * family["vmax"], s * family["vgs_step"]),
        vds=(s * family["vds_step"], s * family["vmax"], s * family["vds_step"]),
        vbs=(0.0, -s * family["vbs_max"], -s * family["vbs_step"]),
        length=lengths,
    )


def temperature_label(temperature):
    return f"{temperature}C" if temperature >= 0 else f"minus{-temperature}C"


def main():
    parser = argparse.ArgumentParser(description="Lookup tables for IHP SG13G2 with ngspice.")
    parser.add_argument("--out", default="luts", help="folder for the tables (default: luts)")
    parser.add_argument("--families", nargs="+", choices=list(FAMILIES), default=list(FAMILIES))
    parser.add_argument("--corners", nargs="+", choices=CORNERS, default=CORNERS)
    parser.add_argument("--temperatures", nargs="+", type=int, default=TEMPERATURES)
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 1) * 3 // 4),
                        help="ngspice runs at a time (default: three quarters of the CPUs)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for family_name in args.families:
        family = FAMILIES[family_name]
        for corner in args.corners:
            for temperature in args.temperatures:
                name = f"sg13g2_{family_name}_{corner}_{temperature_label(temperature)}"
                path = os.path.join(args.out, name)
                if os.path.exists(f"{path}.npz"):
                    print(f"{name}: exists, skipped", flush=True)
                    continue
                start = time.time()
                simulator = NgspiceSimulator(
                    temperature=temperature,
                    lib_mappings=[(os.path.join(MODELS, family["lib"]), f"mos_{corner}")],
                    mos_spice_symbols=("XM1", "n.xm1.n{model}"),
                    device_parameters={"w": WIDTH},
                    parameters_to_save=list(PARAMETERS),
                )
                generator = LookupTableGenerator(
                    description=(f"IHP SG13G2 {family_name.upper()} MOS, mos_{corner}, {temperature} C: "
                                 "ngspice, PSP 103.6, W = 5 um, one finger"),
                    simulator=simulator,
                    model_sweeps={
                        device: transistor_sweep(mos_type, lengths, family)
                        for device, (mos_type, lengths) in family["devices"].items()
                    },
                    n_process=args.processes,
                )
                generator.build(f"{path}_partial")
                os.replace(f"{path}_partial.npz", f"{path}.npz")
                print(f"{name}: built in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
