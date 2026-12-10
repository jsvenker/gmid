"""Checks the device tables of ihp_sg13g2_devices.py against ngspice at points between their grid points.

For each table of a file this draws random points inside the grid (a random value of every bias axis and of the
continuous geometry axes; the discrete ones - emitter count, finger count, the varactor's two lengths and widths,
and the frequency of a noise table - at one of their values), simulates each point on its own with the generator's
netlist and analyses, and compares every quantity of the table with the table's lookup there. A difference is
relative to the larger of the two values, but never to less than the floor below which the quantity counts as zero
(`floor_of`: 10 fA for a current, 10 pS for a conductance, a thousandth of the largest value for a linear quantity,
so that a conductance that changes sign does not count as an error; a current of 1 uA is compared to 1 uA; the PSP-based
MOS capacitors, varactor and clamps, whose operating point is good to about 10 pA - one point gave -0.76 pA, +3.9 pA and
+19 pA with three solver option sets - have 10 pA and 3.2e-30 A^2/Hz, the shot noise of 10 pA). `--valid`
draws only where the table's `valid` mask (the range its model card documents) is 1. Run it where ngspice is (see ihp_sg13g2_devices.py):

    ./kit python3 ../lookup_table_generator/ihp_sg13g2/ihp_sg13g2_devices_check.py ~/work/gmid_luts_devices/sg13g2_hbt_typ_27C.npz --points 40 --valid
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile

import numpy as np

import ihp_sg13g2_devices as generator
from mosplot.lookup import load_tables

DISCRETE = {"nx", "ny"}
DISCRETE_OF = {"sg13_hv_svaricap": {"l", "w", "nx"}}
NOT_COMPARED = {"valid"}  # a mask: its interpolation between 0 and 1 means nothing


FLOORS = {"A": 1e-14, "S": 1e-11, "A^2/Hz": 1e-31}  # 10 fA, 10 pS, the thermal noise of 10 pS: below these a result is at the solver's gmin floor
PSP_FLOORS = {"A": 1e-11, "S": 1e-11, "A^2/Hz": 3.2e-30}
PSP = {"moscap", "varactor", "esd_clamp"}


def floor_of(table, name, floors=FLOORS):
    """Below this a quantity counts as zero: a current below 10 fA, a conductance below 10 pS or a noise density of that
    conductance (where the solver's gmin of 1e-18 S is as large as the device's own leakage), the smallest positive value
    of another logarithmic quantity, 1 per mille of the largest value of a linear one."""
    array = np.abs(table.quantities[name])
    array = array[np.isfinite(array)]
    if array.size == 0:
        return 0.0
    scale = table.scales.get(name, "lin")
    if scale == "slog":
        return max(table.scale_floor.get(name, 1e-30), floors.get(table.units.get(name, ""), 0.0))
    if scale == "log":
        return max(float(array[array > 0].min()) if (array > 0).any() else 0.0, floors.get(table.units.get(name, ""), 0.0))
    return 1e-3 * float(array.max())


def device_of(key, family):
    return {device.key: device for device in generator.FAMILIES[family]["devices"]()}[key]


def sample(table, device, count, rng, only_valid=False):
    """`count` random points {axis: value}. A table that has a `valid` mask can be sampled where it is 1."""
    vector_axes = {name for name, *_ in device.vector_axes}
    discrete = DISCRETE | DISCRETE_OF.get(device.key, set()) | vector_axes
    points = []
    while len(points) < count:
        point = {}
        for name, axis in table.axes.items():
            if name in discrete or len(axis) == 1:
                point[name] = float(rng.choice(axis))
            elif table.scales.get(name) == "log":
                point[name] = float(np.exp(rng.uniform(np.log(axis[0]), np.log(axis[-1]))))
            else:
                point[name] = float(rng.uniform(axis[0], axis[-1]))
        if only_valid and "valid" in table and not table.lookup("valid", **point) > 0.999:
            continue
        points.append(point)
    return points


def simulate(device, point, lib, temperature, options, workdir):
    """The table of the device at one point (its geometry and bias axes cut to that single value)."""
    single = type(device).__new__(type(device))
    single.__dict__.update(device.__dict__)
    single.geometry = [(name, [point[name]], *rest) for name, _, *rest in device.geometry]
    single.bias = [(name, [point[name]], unit) for name, _, unit in device.bias]
    return generator.solve_device(single, lib, temperature, options, 1, workdir, report=lambda *_: None)


def simulated_value(simulated, name, point):
    """The simulated quantity at the point: a scalar, or its element at the point's value of the vector axis."""
    array = simulated.quantities[name].reshape(-1)
    if array.size == 1:
        return float(array[0])
    key = next(key for key, axis in simulated.axes.items() if len(axis) > 1)
    axis = simulated.axes[key]
    return float(array[int(np.argmin(np.abs(np.log10(axis) - np.log10(point[key]))))])


def compare(table, point, simulated, floors):
    """({quantity: relative difference}, {quantity: difference in dB}) of the table's lookup at `point` and the
    simulation. Quantities in dB are compared by their difference; a noise table's minimum noise figure,
    noise resistance and optimum impedance are those of its interpolated chain representation."""
    relative, decibels = {}, {}
    coordinates = {key: point[key] for key in table.axes}
    for name in table.quantities:
        if name in NOT_COMPARED or name not in simulated.quantities:
            continue
        reference = simulated_value(simulated, name, point)
        try:
            looked_up = float(table.lookup(name, **coordinates))
        except ValueError:
            continue
        if not (np.isfinite(reference) and np.isfinite(looked_up)):
            continue
        if table.units.get(name) == "dB":
            decibels[name] = abs(looked_up - reference)
        else:
            relative[name] = abs(looked_up - reference) / max(abs(reference), abs(looked_up), floors[name], 1e-300)
    if "sen" in table:
        try:
            a, b = table.noise_parameters(**coordinates), simulated.noise_parameters(**coordinates)
        except ValueError:
            return relative, decibels
        for name in ("nfmin", "nf50"):
            if np.isfinite(a[name]) and np.isfinite(b[name]):
                decibels[name + "_from_chain"] = abs(float(a[name]) - float(b[name]))
        for name, x, y in (("rn_from_chain", a["rn"], b["rn"]), ("ropt_from_chain", a["zopt"].real, b["zopt"].real), ("xopt_from_chain", a["zopt"].imag, b["zopt"].imag)):
            if np.isfinite(x) and np.isfinite(y):
                relative[name] = abs(float(x) - float(y)) / max(abs(float(x)), abs(float(y)), 1e-3 * floors.get(name.split("_")[0], 0.0), 1e-30)
    return relative, decibels


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--points", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tables", nargs="*", help="only these tables")
    parser.add_argument("--valid", action="store_true", help="only where the table's valid mask is 1")
    parser.add_argument("--worst", type=int, default=0, help="print this many of the worst quantities of each table, with the worst point")
    arguments = parser.parse_args()
    workdir = tempfile.mkdtemp(prefix="devices_check_")
    rng = np.random.default_rng(arguments.seed)
    try:
        for path in arguments.files:
            file = load_tables(path)
            family, corner, temperature = file.meta["family"], file.meta["corner"], file.meta["temperature"]
            spec = generator.FAMILIES[family]
            lib = (os.path.join(generator.MODELS, spec["corners"][corner][0]), spec["corners"][corner][1])
            print(f"== {os.path.basename(path)}", flush=True)
            for key, table in file.items():
                if arguments.tables and key not in arguments.tables:
                    continue
                device = device_of(key, family)
                floors = {name: floor_of(table, name, PSP_FLOORS if family in PSP else FLOORS) for name in table.quantities}
                differences, worst_point, decibels = {}, {}, {}
                for point in sample(table, device, arguments.points, rng, arguments.valid):
                    simulated = simulate(device, point, lib, temperature, device.options or spec["options"], workdir)
                    relative, absolute = compare(table, point, simulated, floors)
                    for name, value in relative.items():
                        differences.setdefault(name, []).append(value)
                        if value >= max(differences[name]):
                            worst_point[name] = point
                    for name, value in absolute.items():
                        decibels.setdefault(name, []).append(value)
                if not differences:
                    print(f"  {key}: nothing to compare", flush=True)
                    continue
                worst = {name: max(values) for name, values in differences.items()}
                median = {name: float(np.median(values)) for name, values in differences.items()}
                top = max(worst, key=worst.get)
                print(f"  {key}: {len(differences[top])} points, {len(worst)} quantities; largest difference {100 * worst[top]:.2f} % ({top}), "
                      f"median over the quantities of their largest {100 * np.median(list(worst.values())):.3f} %, of their medians {100 * np.median(list(median.values())):.4f} %", flush=True)
                for name in sorted(worst, key=worst.get, reverse=True)[: arguments.worst]:
                    where = ", ".join(f"{k}={v:.4g}" for k, v in worst_point[name].items())
                    print(f"      {name:20s} max {100 * worst[name]:8.3f} %  median {100 * median[name]:8.4f} %   worst at {where}", flush=True)
                for name, values in sorted(decibels.items()):
                    print(f"      {name:20s} max {max(values):8.4f} dB  median {float(np.median(values)):8.5f} dB", flush=True)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
