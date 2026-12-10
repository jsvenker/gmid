"""Checks the noise tables of the bipolar transistors against ngspice with source impedances the fit never used.

The four numbers of a noise table (Sen, Sin, Cr, Ci) predict the noise figure for any source impedance. Here ngspice
simulates a transistor at a grid point of the table, with a plain netlist of its own (the base fed through a source
resistance R and an inductor L from a voltage source, the collector at its DC voltage, the noise current of the
collector read by an ideal transimpedance amplifier), takes the noise figure of that source, F = 1 + (Sv - 4 k T R) /
(4 k T0 R) with Sv the input-referred noise of ngspice's noise analysis, and compares it with the table's `noise_figure`.

    ./kit python3 ../lookup_table_generator/ihp_sg13g2/ihp_sg13g2_devices_noise_check.py ~/work/gmid_luts_devices/sg13g2_hbt_typ_27C.npz
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import tempfile

import numpy as np

from mosplot.lookup import load_tables
from mosplot.lookup.device_table import BOLTZMANN, REFERENCE_TEMPERATURE

MODELS = os.path.join(os.environ.get("PDK_ROOT", "/foss/pdks"), "ihp-sg13g2", "libs.tech", "ngspice", "models")

# (table, subcircuit, its instance parameters, the geometry axes of the table's grid point, the VBE of the points)
CASES = [
    ("npn13G2_noise", "npn13G2", "Nx=2", dict(nx=2.0), (0.74, 0.86, 0.94)),
    ("npn13G2l_noise", "npn13G2l", "Nx=3 le=1.5u", dict(nx=3.0, el=1.5), (0.74, 0.86, 0.94)),
    ("npn13G2v_noise", "npn13G2v", "Nx=2 le=3u", dict(nx=2.0, el=3.0), (0.70, 0.78, 0.84)),
]
SOURCES = [(50.0, 0.0), (500.0, 0.0), (20.0, 30.0), (100.0, 200.0), (5.0, 60.0)]  # R (ohm), X (ohm, from an inductor)


def deck(lib, temperature, subckt, instance, vbe, vce, frequency, resistance, reactance):
    w = 2 * math.pi * frequency
    inductance = reactance / w if reactance > 0 else 1e-15
    return "\n".join([
        "* noise check", f".lib {lib[0]} {lib[1]}", f".options TEMP={temperature} TNOM=27 gmin=1e-18 abstol=1e-18 reltol=1e-4",
        "VBB bbb 0 0.8", "RS bbb y 0.01", "LS y x 1e-15", "VIN x b dc 0 ac 1", f"VC c 0 {vce}", "VS bn 0 0", "Hc nz 0 VC 1e6",
        f"Xq1 c b 0 bn {subckt} {instance}", ".control", "set num_threads=1",
        f"alter vbb dc = {vbe}", "op", f"let ibv = @q.xq1.q{subckt.lower()}[ib]",
        f"alter rs = {resistance:g}", f"alter ls = {inductance:g}", f"alter vbb dc = {vbe} + ibv * {resistance:g}",
        f"noise v(nz) vin lin 1 {frequency:g} {frequency:g}", "let sv = noise1.inoise_spectrum^2", "echo SV $&sv", ".endc", ".end",
    ]) + "\n"


def run(text, workdir):
    path = os.path.join(workdir, "n.cir")
    with open(path, "w") as file:
        file.write(text)
    out = subprocess.run(["ngspice", "-b", path], cwd=workdir, capture_output=True, text=True, timeout=300).stdout
    return float(re.search(r"^SV (\S+)", out, flags=re.M).group(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("file")
    parser.add_argument("--frequencies", nargs="*", type=float, default=[10 ** 9.0, 10 ** 9.6, 10 ** 10.0, 10 ** 10.6])
    arguments = parser.parse_args()
    file = load_tables(arguments.file)
    corner, temperature = file.meta["corner"], file.meta["temperature"]
    lib = (os.path.join(MODELS, "cornerHBT.lib"), f"hbt_{corner}")
    kelvin = temperature + 273.15
    worst = {}
    with tempfile.TemporaryDirectory(prefix="noise_check_") as workdir:
        for table_name, subckt, instance, geometry, vbes in CASES:
            table = file[table_name]
            differences = []
            for vbe in vbes:
                for frequency in arguments.frequencies:
                    frequency = float(table.axes["f"][np.argmin(np.abs(np.log10(table.axes["f"]) - np.log10(frequency)))])
                    for resistance, reactance in SOURCES:
                        sv = run(deck(lib, temperature, subckt, instance, vbe, 1.0, frequency, resistance, reactance), workdir)
                        direct = 1 + (sv - 4 * BOLTZMANN * kelvin * resistance) / (4 * BOLTZMANN * REFERENCE_TEMPERATURE * resistance)
                        predicted = float(table.noise_figure(complex(resistance, reactance), vbe=vbe, vce=1.0, f=frequency, **geometry))
                        if math.isfinite(predicted):
                            differences.append(abs(10 * math.log10(direct) - predicted))
            if differences:
                worst[table_name] = max(differences)
                print(f"{table_name}: {len(differences)} cases (VBE {list(vbes)}, f {[f'{f:.3g}' for f in arguments.frequencies]} Hz, "
                      f"{len(SOURCES)} source impedances): largest difference {max(differences):.4f} dB, median {float(np.median(differences)):.5f} dB", flush=True)
    return worst


if __name__ == "__main__":
    main()
