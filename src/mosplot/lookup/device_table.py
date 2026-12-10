"""Lookup tables of devices that are not MOS transistors: bipolar transistors, capacitors,
varactors, diodes and ESD clamps.

A MOS table (`mosplot.table`, `Device`) is built around one transistor. These devices have
other axes (VBE and VCE, a voltage across a capacitor, an emitter length) and other
quantities (currents, admittances, noise densities), so they have a table of their own: a
regular grid, one array per quantity.

    from mosplot.lookup import load_tables

    file = load_tables("sg13g2_hbt_typ_27C.npz")      # one file: several tables
    hbt = file["npn13G2"]
    hbt.axes                                          # nx, vbe, vce
    hbt.lookup("ic", nx=1, vbe=0.85, vce=1.0)
    hbt.lookup("gm", nx=1, vbe=hbt.solve("vbe", "ic", 1e-3, nx=1, vce=1.0), vce=1.0)

Between grid points the quantities are interpolated linearly along every axis; currents and
other quantities that span decades are interpolated in a signed logarithmic scale (the table
says which: `scales`), so an exponential I(V) is interpolated at a fraction of a percent
with a grid of 10 mV. The axes that scale the device (`size_axes`: a width and a length, an
emitter count) are the exception: an area, a perimeter or a count is linear in them, so a
quantity is interpolated linearly in its own value along them (in the logarithm, the middle
of 5 to 10 um would come out 5.7 % low) and in its scale along the others. A quantity
outside the grid raises ValueError (`extrapolate="clip"` holds it at the edge instead). A
point where the simulation did not converge is NaN, and so is every lookup that interpolates
to it.

A file is a numpy .npz without pickled objects: `__meta__` (JSON: pdk, family, corner,
temperature, generator), and for each table <name>: `<name>/__attrs__` (JSON: axes, units,
scales, descriptions, size_axes), `<name>/axis/<axis>` (increasing 1-D array) and `<name>/<quantity>`
(array of shape len(axis_1) x len(axis_2) x ...).
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterator, Mapping

import numpy as np

SCHEMA = 1

BOLTZMANN = 1.380649e-23  # J/K
ELEMENTARY_CHARGE = 1.602176634e-19  # C
REFERENCE_TEMPERATURE = 290.0  # K, the T0 of noise figures

# Scales a quantity is interpolated in: "lin", "log" (positive values), "slog" (signed
# logarithm, linear below the table's floor x0 = scale_floor[quantity])
_FLOOR = 1e-30


def _forward(values, scale, floor):
    values = np.asarray(values, dtype=float)
    if scale == "lin":
        return values
    if scale == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(values > 0, np.log10(np.where(values > 0, values, 1.0)), np.nan)
    if scale == "slog":
        return np.sign(values) * np.log10(1.0 + np.abs(values) / floor)
    raise ValueError(f"unknown scale {scale!r}")


def _inverse(values, scale, floor):
    values = np.asarray(values, dtype=float)
    if scale == "lin":
        return values
    if scale == "log":
        return 10.0**values
    return np.sign(values) * floor * (10.0 ** np.abs(values) - 1.0)


class Table:
    """A regular grid of simulated quantities.

    axes          name -> increasing 1-D array, in the order of the arrays' dimensions
    quantities    name -> array of shape (len(axis) for axis in axes)
    units         name -> unit text, for axes and quantities
    scales        quantity -> "lin" (default), "log" or "slog"; axis -> "lin" or "log"
    scale_floor   quantity -> floor x0 of its "slog" scale
    descriptions  name -> what it is
    size_axes     axes along which the quantities scale with the device (width, length, count)
    attrs         anything else worth keeping (device, subcircuit, terminals, notes)
    """

    def __init__(self, name, axes, quantities, units=None, scales=None, scale_floor=None, descriptions=None, attrs=None, size_axes=()):
        self.name = name
        self.axes = {key: np.asarray(value, dtype=float) for key, value in axes.items()}
        shape = tuple(len(axis) for axis in self.axes.values())
        for key, axis in self.axes.items():
            if axis.ndim != 1 or len(axis) < 1 or np.any(np.diff(axis) <= 0):
                raise ValueError(f"{name}: axis {key} must be 1-D and increasing")
        self.quantities = {}
        for key, array in quantities.items():
            array = np.asarray(array, dtype=float)
            if array.shape != shape:
                raise ValueError(f"{name}: {key} has shape {array.shape}, the axes {shape}")
            self.quantities[key] = array
        self.units = dict(units or {})
        self.scales = dict(scales or {})
        self.scale_floor = dict(scale_floor or {})
        self.descriptions = dict(descriptions or {})
        self.attrs = dict(attrs or {})
        self.size_axes = tuple(size_axes)
        unknown = [key for key in self.size_axes if key not in self.axes]
        if unknown:
            raise ValueError(f"{name}: size_axes {unknown} are not axes")

    def __repr__(self):
        grid = " x ".join(f"{key}[{len(axis)}]" for key, axis in self.axes.items())
        return f"Table({self.name!r}, {grid}, {len(self.quantities)} quantities)"

    def __contains__(self, quantity):
        return quantity in self.quantities

    # -- interpolation

    def _scale(self, quantity):
        return self.scales.get(quantity, "lin"), self.scale_floor.get(quantity, _FLOOR)

    def _locate(self, key, value, extrapolate):
        axis = self.axes[key]
        value = np.asarray(value, dtype=float)
        if len(axis) == 1:
            if extrapolate == "error" and np.any(~np.isclose(value, axis[0], rtol=1e-9, atol=0)):
                raise ValueError(f"{self.name}: {key} = {value} but the table has only {axis[0]}")
            return np.zeros(value.shape, dtype=int), np.zeros(value.shape)
        scale = self.scales.get(key, "lin")
        grid = np.log10(axis) if scale == "log" else axis
        point = np.log10(np.where(value > 0, value, np.nan)) if scale == "log" else value
        low, high = grid[0], grid[-1]
        slack = 1e-9 * (high - low)
        if extrapolate == "error" and np.any((point < low - slack) | (point > high + slack) | np.isnan(point)):
            raise ValueError(f"{self.name}: {key} = {value} is outside {axis[0]:g} .. {axis[-1]:g}")
        point = np.clip(point, low, high)
        index = np.clip(np.searchsorted(grid, point, side="right") - 1, 0, len(grid) - 2)
        weight = (point - grid[index]) / (grid[index + 1] - grid[index])
        return index, weight

    def lookup(self, quantity, extrapolate="error", **coordinates):
        """The quantity at the given value of every axis (scalars or arrays, broadcast together)."""
        if quantity not in self.quantities:
            raise KeyError(f"{self.name} has no {quantity}; it has {sorted(self.quantities)}")
        missing = [key for key in self.axes if key not in coordinates]
        extra = [key for key in coordinates if key not in self.axes]
        if missing or extra:
            raise TypeError(f"{self.name} takes {list(self.axes)}; missing {missing}, unknown {extra}")
        values = np.broadcast_arrays(*[np.asarray(coordinates[key], dtype=float) for key in self.axes])
        located = [self._locate(key, value, extrapolate) for key, value in zip(self.axes, values)]
        scale, floor = self._scale(quantity)
        grid = _forward(self.quantities[quantity], scale, floor)
        size = [k for k, key in enumerate(self.axes) if key in self.size_axes]
        rest = [k for k in range(len(located)) if k not in size]
        sizes = [len(axis) for axis in self.axes.values()]

        def weight_of(axes, steps):
            weight = np.ones(values[0].shape)
            for k, step in zip(axes, steps):
                weight = weight * (located[k][1] if step else 1.0 - located[k][1])
            return weight

        total = np.zeros(values[0].shape)
        index = [None] * len(located)
        for outer in itertools.product((0, 1), repeat=len(size)):
            for k, step in zip(size, outer):
                index[k] = np.minimum(located[k][0] + step, sizes[k] - 1)
            inner = np.zeros(values[0].shape)
            for corner in itertools.product((0, 1), repeat=len(rest)):
                for k, step in zip(rest, corner):
                    index[k] = np.minimum(located[k][0] + step, sizes[k] - 1)
                weight = weight_of(rest, corner)
                inner = inner + np.where(weight > 0, weight * grid[tuple(index)], 0.0)
            # along the size axes the quantity itself is blended, along the others its scale
            blended = _inverse(inner, scale, floor) if size else inner
            outer_weight = weight_of(size, outer)
            total = total + np.where(outer_weight > 0, outer_weight * blended, 0.0)
        result = total if size else _inverse(total, scale, floor)
        return float(result) if result.ndim == 0 else result

    def ratio(self, numerator, denominator, **coordinates):
        """lookup(numerator) / lookup(denominator): gm over IC, IC over emitter length, ..."""
        return self.lookup(numerator, **coordinates) / self.lookup(denominator, **coordinates)

    def solve(self, axis, quantity, value, extrapolate="error", **coordinates):
        """The value of `axis` where `quantity` equals `value`, the other axes at `coordinates`:
        the first crossing along the increasing axis. `value` may be an array."""
        if axis not in self.axes:
            raise KeyError(f"{self.name} has no axis {axis}; it has {list(self.axes)}")
        grid = self.axes[axis]
        along = np.asarray(self.lookup(quantity, extrapolate=extrapolate, **coordinates, **{axis: grid}))
        scale, floor = self._scale(quantity)
        along = _forward(along, scale, floor)
        target = np.atleast_1d(_forward(value, scale, floor))
        position = np.log10(grid) if self.scales.get(axis, "lin") == "log" else grid
        found = []
        for goal in target:
            difference = along - goal
            crossing = np.where((difference[:-1] * difference[1:] <= 0) & np.isfinite(difference[:-1]) & np.isfinite(difference[1:]))[0]
            if len(crossing) == 0:
                shown = _inverse(np.array([np.nanmin(along), np.nanmax(along)]), scale, floor)
                raise ValueError(f"{self.name}: {quantity} = {_inverse(goal, scale, floor):g} is outside {shown[0]:g} .. {shown[1]:g} along {axis}")
            low = crossing[0]
            span = along[low + 1] - along[low]
            fraction = 0.0 if span == 0 else (goal - along[low]) / span
            at = position[low] + fraction * (position[low + 1] - position[low])
            found.append(10.0**at if self.scales.get(axis, "lin") == "log" else at)
        found = np.array(found)
        return float(found[0]) if np.ndim(value) == 0 else found

    def complex_quantity(self, name, **coordinates):
        """A complex quantity stored as <name>_re and <name>_im (an admittance such as y_g_g_1G or y11_100M),
        on the grid or, with coordinates, interpolated."""
        if coordinates:
            return self.lookup(f"{name}_re", **coordinates) + 1j * self.lookup(f"{name}_im", **coordinates)
        return self.quantities[f"{name}_re"] + 1j * self.quantities[f"{name}_im"]

    def noise_figure(self, source_impedance, **coordinates):
        """Noise figure in dB of a noise table (quantities sen, sin, cr, ci: the chain representation of the noise) with a
        source impedance (complex, ohm) at T0 = 290 K: F = 1 + (Sen + |Zs|^2 Sin + 2 (R Cr + X Ci)) / (4 k T0 R)."""
        zs = np.asarray(source_impedance, dtype=complex)
        sen, sin_, cr, ci = (self.lookup(name, **coordinates) for name in ("sen", "sin", "cr", "ci"))
        r, x = zs.real, zs.imag
        factor = 1.0 + (sen + (r * r + x * x) * sin_ + 2.0 * (r * cr + x * ci)) / (4.0 * BOLTZMANN * REFERENCE_TEMPERATURE * r)
        return 10.0 * np.log10(factor)

    def noise_parameters(self, **coordinates):
        """The noise parameters of a noise table at T0 = 290 K from its interpolated chain representation (more accurate
        than interpolating the stored derived quantities, which are quotients and square roots of it): minimum noise
        figure `nfmin` (dB), noise resistance `rn` (ohm), optimum source impedance `zopt` (complex, ohm) and the noise
        figure `nf50` (dB) with a 50 ohm source."""
        sen, sin_, cr, ci = (self.lookup(name, **coordinates) for name in ("sen", "sin", "cr", "ci"))
        kt0 = BOLTZMANN * REFERENCE_TEMPERATURE
        r_opt = np.sqrt(np.maximum(sen * sin_ - ci * ci, 0.0)) / sin_
        x_opt = -ci / sin_
        f_min = 1.0 + (r_opt * sin_ + cr) / (2.0 * kt0)
        f_50 = 1.0 + (sen + 2500.0 * sin_ + 100.0 * cr) / (4.0 * kt0 * 50.0)
        return {"nfmin": 10.0 * np.log10(f_min), "rn": sen / (4.0 * kt0), "zopt": r_opt + 1j * x_opt, "nf50": 10.0 * np.log10(f_50)}

    # -- files

    def _attrs_json(self):
        return json.dumps(
            {
                "axes": list(self.axes),
                "units": self.units,
                "scales": self.scales,
                "scale_floor": self.scale_floor,
                "descriptions": self.descriptions,
                "size_axes": list(self.size_axes),
                "attrs": self.attrs,
            },
            sort_keys=True,
        )


class TableFile(Mapping):
    """The tables of one file by name, and its `meta`."""

    def __init__(self, tables, meta):
        self.tables = dict(tables)
        self.meta = dict(meta)

    def __getitem__(self, name):
        try:
            return self.tables[name]
        except KeyError:
            raise KeyError(f"no table {name!r}; the file has {list(self.tables)}") from None

    def __iter__(self) -> Iterator[str]:
        return iter(self.tables)

    def __len__(self):
        return len(self.tables)


def save_tables(path, tables, meta=None):
    """Writes the tables (an iterable of `Table`) and `meta` (a JSON-able dict) to an .npz."""
    arrays = {"__meta__": np.array(json.dumps({"schema": SCHEMA, **(meta or {})}, sort_keys=True))}
    for table in tables:
        arrays[f"{table.name}/__attrs__"] = np.array(table._attrs_json())
        for key, axis in table.axes.items():
            arrays[f"{table.name}/axis/{key}"] = axis
        for key, array in table.quantities.items():
            arrays[f"{table.name}/{key}"] = array
    with open(path, "wb") as handle:
        np.savez_compressed(handle, **arrays)


def load_tables(path):
    """Reads a file written by `save_tables`."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["__meta__"]))
        if meta.get("schema") != SCHEMA:
            raise ValueError(f"{path}: schema {meta.get('schema')}, this reader reads {SCHEMA}")
        names = sorted({key.split("/", 1)[0] for key in data.files if key != "__meta__"})
        tables = {}
        for name in names:
            attrs = json.loads(str(data[f"{name}/__attrs__"]))
            axes = {key: data[f"{name}/axis/{key}"] for key in attrs["axes"]}
            reserved = {f"{name}/__attrs__"} | {f"{name}/axis/{key}" for key in axes}
            quantities = {key.split("/", 1)[1]: data[key] for key in data.files if key.startswith(name + "/") and key not in reserved}
            tables[name] = Table(
                name, axes, quantities, units=attrs["units"], scales=attrs["scales"], scale_floor=attrs["scale_floor"],
                descriptions=attrs["descriptions"], attrs=attrs["attrs"], size_axes=attrs.get("size_axes", ()),
            )
    return TableFile(tables, meta)


def thermal_voltage(temperature_celsius):
    """kT/q in volts."""
    return 8.617333262e-5 * (temperature_celsius + 273.15)


def shot_noise(current):
    """Shot-noise current density 2 q |I| in A^2/Hz."""
    return 2.0 * ELEMENTARY_CHARGE * np.abs(current)


def thermal_noise(conductance, temperature_celsius):
    """Thermal noise current density 4 k T G in A^2/Hz."""
    return 4.0 * BOLTZMANN * (temperature_celsius + 273.15) * np.asarray(conductance)


def decades(low, high, per_decade):
    """Log-spaced values from `low` to `high`, `per_decade` per decade."""
    count = round(math.log10(high / low) * per_decade) + 1
    return np.logspace(math.log10(low), math.log10(high), count)
