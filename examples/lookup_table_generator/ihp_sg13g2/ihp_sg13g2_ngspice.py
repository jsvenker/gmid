"""Lookup tables for IHP SG13G2 (PDK ihp-sg13g2), ngspice with the PDK's PSP 103.6 models.

One table per device family, process corner and temperature, holding the family's NMOS and
PMOS:

    sg13g2_lv_<corner>_<temperature>.npz      sg13_lv_nmos, sg13_lv_pmos        1.2 V core devices
    sg13g2_hv_<corner>_<temperature>.npz      sg13_hv_nmos, sg13_hv_pmos        3.3 V I/O devices
    sg13g2_lv_rf_<corner>_<temperature>.npz   sg13_lv_rf_nmos, sg13_lv_rf_pmos  } the same models
    sg13g2_hv_rf_<corner>_<temperature>.npz   sg13_hv_rf_nmos, sg13_hv_rf_pmos  } with rfmode=1

Corners tt, ss, ff, sf and fs (the mos_<corner> sections of cornerMOSlv.lib and cornerMOShv.lib),
temperatures 27, -40 and 125 C (27C, minus40C, 125C in the names); --pairs builds chosen
combinations instead of all of them. A table that exists is skipped, and each is written under
a temporary name first, so a stopped run continues where it stopped.

Run it where ngspice loads the PSP models (OSDI) through the PDK's .spiceinit: with the
toolchain of examples/jespers_murmann_sg13g2 (setup_toolchain.sh), from that folder,

    ./kit python3 ../lookup_table_generator/ihp_sg13g2/ihp_sg13g2_ngspice.py --out ~/work/gmid_luts
    ... --families lv_rf hv_rf --pairs tt:27 ss:125 ff:-40

or in the IIC-OSIC-TOOLS container, with PYTHONPATH naming this clone's src folder.

The reference device is 40 um wide in 20 fingers of 2 um, the finger width of Jespers and
Murmann's book (Appendix 3). These models depend on the layout. The threshold voltage depends
on the finger width: at VGS = 0.6 V the LV NMOS carries 30 A/m in a 10 um finger and 21 A/m in
2 um ones. The gate's fringe capacitance is that of one finger whatever their number
(CFRW / ng), 0.8 fF for a device of 2 um fingers, so a single 5 um finger has a third more gate
capacitance per width than many fingers of 2 um; with 20 fingers that fixed part is 1.6 % of
the table's gate capacitance. And an even number of fingers shares every drain between two
gates. Size with these tables for an even number of 2 um fingers, ng = W / 2 um; every
quantity that scales with width is per 40 um.

cgg, cgs and cgd include the overlap capacitances, cdd and css the overlap and junction
capacitances of their terminal. sth is the thermal noise density of the drain current, sfl its
flicker noise density at 1 Hz (A^2/Hz). VDS starts at 0 V (switches).
"""

import argparse
import os
import time

from mosplot.lookup_table_generator import LookupTableGenerator, TransistorSweep
from mosplot.lookup_table_generator.simulators import NgspiceSimulator

MODELS = os.path.join(os.environ.get("PDK_ROOT", "/foss/pdks"), "ihp-sg13g2", "libs.tech", "ngspice", "models")

WIDTH = 40e-6
FINGERS = 20

# PSP has no vdssat (BSIM4's); weff is constant, so it lands in the device parameters
PARAMETERS = ["id", "weff", "vth", "vdsat", "gm", "gmbs", "gds", "cgg", "cgs", "cbg", "cgd", "cdd", "css", "sth", "sfl"]

CORNERS = ["tt", "ss", "ff", "sf", "fs"]
TEMPERATURES = [27, -40, 125]


def _um(*values):
    return [value * 1e-6 for value in values]


# steps of at most 40 %: what scales as 1/L then stays within 3 % of a straight line between two lengths
LV_LENGTHS = _um(0.13, 0.15, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 7, 10)
HV_LENGTHS = _um(0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 7, 10)
LV_VSB = [round(0.1 * step, 1) for step in range(13)]
# closer together where the threshold voltage bends most
HV_VSB = [0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.3]

# Lengths over the model cards' ranges (LV from 0.13 um, HV NMOS from 0.45 um and PMOS from 0.4 um,
# all to 10 um). Voltages: LV to the 1.5 V of its model card, HV to 3.6 V, its 3.3 V supply plus
# 10 %. With 10 mV steps in VGS, the current interpolates within about 1 % in weak inversion.
LV = {
    "lib": "cornerMOSlv.lib",
    "devices": {"sg13_lv_nmos": ("nmos", LV_LENGTHS), "sg13_lv_pmos": ("pmos", LV_LENGTHS)},
    "vmax": 1.5, "vgs_step": 0.01, "vds_step": 0.02, "vsb": LV_VSB, "parameters": {},
}
HV = {
    "lib": "cornerMOShv.lib",
    "devices": {"sg13_hv_nmos": ("nmos", HV_LENGTHS), "sg13_hv_pmos": ("pmos", _um(0.4) + HV_LENGTHS)},
    "vmax": 3.6, "vgs_step": 0.01, "vds_step": 0.05, "vsb": HV_VSB, "parameters": {},
}
FAMILIES = {
    "lv": LV,
    "hv": HV,
    "lv_rf": dict(LV, parameters={"rfmode": 1}),
    "hv_rf": dict(HV, parameters={"rfmode": 1}),
}


def transistor_sweep(mos_type, lengths, family, model):
    """VGS and VDS from 0 to vmax, VBS over the family's reverse bias; PMOS with the signs turned."""
    s = 1 if mos_type == "nmos" else -1
    return TransistorSweep(
        mos_type=mos_type,
        vgs=(0.0, s * family["vmax"], s * family["vgs_step"]),
        vds=(0.0, s * family["vmax"], s * family["vds_step"]),
        vbs=[-s * vsb if vsb else 0.0 for vsb in family["vsb"]],
        length=lengths,
        model=model,
    )


def temperature_label(temperature):
    return f"{temperature}C" if temperature >= 0 else f"minus{-temperature}C"


def corner_and_temperature(text):
    corner, _, temperature = text.partition(":")
    if corner not in CORNERS or not temperature:
        raise argparse.ArgumentTypeError(f"{text!r} is not <corner>:<temperature>, e.g. ss:125")
    return corner, int(temperature)


def main():
    parser = argparse.ArgumentParser(description="Lookup tables for IHP SG13G2 with ngspice.")
    parser.add_argument("--out", default="luts", help="folder for the tables (default: luts)")
    parser.add_argument("--families", nargs="+", choices=list(FAMILIES), default=["lv", "hv"])
    parser.add_argument("--corners", nargs="+", choices=CORNERS, default=CORNERS)
    parser.add_argument("--temperatures", nargs="+", type=int, default=TEMPERATURES)
    parser.add_argument("--pairs", nargs="+", type=corner_and_temperature, metavar="CORNER:TEMPERATURE",
                        help="these combinations, e.g. tt:27 ss:125 ff:-40, instead of every corner at every temperature")
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 1) * 3 // 4),
                        help="ngspice runs at a time (default: three quarters of the CPUs)")
    parser.add_argument("--lengths", nargs="+", type=float, metavar="UM",
                        help="channel lengths in um for every device, instead of the family's own")
    parser.add_argument("--width", type=float, default=WIDTH * 1e6, help="device width in um (default: 40)")
    parser.add_argument("--fingers", type=int, default=FINGERS, help="its number of fingers (default: 20)")
    parser.add_argument("--tag", default="", help="added to the file names (sg13g2_lv_tt_27C_<tag>.npz) for tables of other settings")
    args = parser.parse_args()
    pairs = args.pairs or [(corner, temperature) for corner in args.corners for temperature in args.temperatures]
    width, fingers = args.width * 1e-6, args.fingers

    os.makedirs(args.out, exist_ok=True)
    for family_name in args.families:
        family = FAMILIES[family_name]
        rf = "_rf" if family["parameters"].get("rfmode") else ""
        for corner, temperature in pairs:
            name = f"sg13g2_{family_name}_{corner}_{temperature_label(temperature)}" + (f"_{args.tag}" if args.tag else "")
            path = os.path.join(args.out, name)
            if os.path.exists(f"{path}.npz"):
                print(f"{name}: exists, skipped", flush=True)
                continue
            start = time.time()
            simulator = NgspiceSimulator(
                temperature=temperature,
                lib_mappings=[(os.path.join(MODELS, family["lib"]), f"mos_{corner}")],
                mos_spice_symbols=("XM1", "n.xm1.n{model}"),
                device_parameters={"w": width, "ng": fingers, **family["parameters"]},
                parameters_to_save=list(PARAMETERS),
            )
            generator = LookupTableGenerator(
                description=(f"IHP SG13G2 {family_name.upper().replace('_', ' ')} MOS, mos_{corner}, {temperature} C: "
                             f"ngspice, PSP 103.6, W = {args.width:g} um in {fingers} fingers"),
                simulator=simulator,
                model_sweeps={
                    # sg13_lv_nmos with rfmode=1 is the table's sg13_lv_rf_nmos
                    device.replace("_nmos", f"{rf}_nmos").replace("_pmos", f"{rf}_pmos"):
                        transistor_sweep(mos_type, _um(*args.lengths) if args.lengths else lengths, family, device)
                    for device, (mos_type, lengths) in family["devices"].items()
                },
                n_process=args.processes,
            )
            generator.build(f"{path}_partial")
            os.replace(f"{path}_partial.npz", f"{path}.npz")
            print(f"{name}: built in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
