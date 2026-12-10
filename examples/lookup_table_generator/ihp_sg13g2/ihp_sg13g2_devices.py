"""Lookup tables for the devices of IHP SG13G2 (PDK ihp-sg13g2) that are not MOS transistors: the
SiGe bipolar transistors, MOS capacitors, the varactor, the ESD clamps and the diodes. ngspice with the
PDK's own models (VBIC and Gummel-Poon for the bipolars, PSP and the mosvar OSDI model for the MOS
devices, SPICE diodes). Mosplot's generator is for MOSFETs only; this one writes the tables that
`mosplot.lookup.load_tables` reads (see its docstring for the file layout).

    sg13g2_hbt_<corner>_<T>.npz        npn13G2, npn13G2l, npn13G2v (and their _5t versions), pnpMPA
                                       corners typ, bcs, wcs        (the hbt_<corner> sections of cornerHBT.lib)
    sg13g2_moscap_tt_<T>.npz           sg13_moscap_n, sg13_moscap_p
    sg13g2_varactor_<corner>_<T>.npz   sg13_hv_svaricap
    sg13g2_esd_clamp_<corner>_<T>.npz  nmoscl_2, nmoscl_4
    sg13g2_diode_<corner>_<T>.npz      dantenna, dpantenna, schottky_nbl1, diodevdd_2kv/4kv, diodevss_2kv/4kv,
                                       dpwdnw and ddnwpsub (the two diodes of isolbox)
                                       corners tt, ss, ff (cornerDIO.lib; they change the Schottky diode only)

MOS corners are tt, ss, ff, sf and fs. Temperatures are 27, -40 and 125 C (27C, minus40C, 125C in the
names). A table that exists is skipped, and each is written under a temporary name first.

Every table point is an ngspice operating point followed by small-signal analyses, in loops of one
ngspice process per chunk of points, so the quantities are those of the external terminals (including
every parasitic resistance and capacitance of the model) as well as the model's own operating-point
values. Run it where ngspice loads the PDK's OSDI models through its .spiceinit, from the folder of
examples/jespers_murmann_sg13g2:

    ./kit python3 ../lookup_table_generator/ihp_sg13g2/ihp_sg13g2_devices.py --out ~/work/gmid_luts_devices
    ... --families hbt --pairs typ:27 --processes 24

`--quick` thins the grids (the first and last geometry point of each axis, every fourth bias point) for a test run;
`--tag` adds a suffix to the file names; `--devices dpwdnw ddnwpsub --force` rebuilds only those tables of the files
that exist and keeps their other tables.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

from mosplot.lookup.device_table import Table, load_tables, save_tables

MODELS = os.path.join(os.environ.get("PDK_ROOT", "/foss/pdks"), "ihp-sg13g2", "libs.tech", "ngspice", "models")
TEMPERATURES = (-40, 27, 125)
LABEL = {-40: "minus40C", 27: "27C", 125: "125C"}
CHUNK = 350  # points per ngspice process: a control-script line holds a few thousand characters at most
TIMEOUT = 300  # seconds of one ngspice process; a point whose operating point does not converge can stall it
RETRY_CHUNK = 20
RESCUE = "gmin=1e-16 abstol=1e-16 reltol=1e-3 itl1=500 itl2=500"  # a point that fails even alone is tried once more with these, which a few converge with
OFFSET = 100.0  # `compose` stops at its first value that starts with a minus sign: the axes go to ngspice shifted up by this


def label(temperature):
    return LABEL.get(temperature, f"{temperature}C")


# ---------------------------------------------------------------------------------------------------
# ngspice jobs


class Job:
    """One ngspice process: a chunk of the flat bias grid of one geometry point."""

    def __init__(self, tag, deck, indices):
        self.tag, self.deck, self.indices = tag, deck, indices


def run_job(job, workdir):
    base = os.path.join(workdir, job.tag)
    with open(base + ".cir", "w") as file:
        file.write(job.deck)
    try:
        process = subprocess.run(
            ["ngspice", "-b", "-o", base + ".log", base + ".cir"],
            cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=TIMEOUT,
        )
        output = process.stdout
    except subprocess.TimeoutExpired as expired:
        output = expired.stdout
    text = output.decode(errors="replace") if isinstance(output, bytes) else (output or "")
    if os.path.exists(base + ".log"):
        with open(base + ".log", errors="replace") as file:
            text += file.read()
    return text


_ROW = re.compile(r"^R (\d+) (.*)$")


def parse_rows(text, names):
    """{index: {name: [values]}} from the lines `R <index> NAME value ... NAME value ...` of the log; a
    name whose values are missing (an analysis that failed at that point) is [NaN]."""
    known = set(names)
    rows = {}
    for line in text.splitlines():
        match = _ROW.match(line)
        if not match:
            continue
        values, current = {}, None
        for token in match.group(2).split():
            if token in known:
                current = token
                values[current] = []
            elif current is not None:
                try:
                    values[current].append(float(token))
                except ValueError:
                    pass
        values = {name: numbers or [math.nan] for name, numbers in values.items()}
        rows.setdefault(int(match.group(1)), {}).update(values)
    return rows


def number(value):
    return f"{value:.9g}"


def control(axes_values, indices, body, extra=()):
    """The .control block: loops over the points `indices` of the flat grid. `axes_values` maps each bias
    axis to its values at those points; the body sees them as scalars named like the axes, and echoes
    `R <index> NAME value ...` lines. Every point also reports the values it applied (AX_<axis>), which the
    caller checks against the grid."""
    lines = ["set num_threads=1"]
    lines.append("compose idx values " + " ".join(str(int(i)) for i in indices))
    for name, values in axes_values.items():
        lines.append(f"compose a_{name}_v values " + " ".join(number(v + OFFSET) for v in values))
    lines.append("let k = 0")
    lines.append(f"while k < {len(indices)}")
    lines.append("  let kk = idx[k]")
    for name in axes_values:
        lines.append(f"  let a_{name} = a_{name}_v[k] - {OFFSET:g}")
    lines.append("  echo R $&kk " + " ".join(f"AX_{name.upper()} $&a_{name}" for name in axes_values))
    lines += ["  " + line for line in body]
    lines += ["  destroy all", "  let k = k + 1", "end"]
    return lines


# ---------------------------------------------------------------------------------------------------
# families


class Device:
    """What a table of one device needs: the geometry points, the bias grid, one ngspice circuit per
    geometry point, the control lines for one bias point and the quantities made of what they print."""

    key = ""
    subckt = ""
    notes = ""
    geometry: list = []  # [(axis, values, unit, scale)]
    bias: list = []  # [(axis, values, unit)]
    names: list = []  # the NAMEs echoed
    lengths: dict = {}  # NAME -> number of values it carries (default 1)
    options = None  # ngspice options of this device instead of its family's
    vector_axes: list = []  # [(axis, values, unit, scale)] the axes of the vectors, after the bias axes
    size_scaling = True  # the quantities scale with the geometry (area, perimeter, count): the table interpolates them linearly along it
    current_names: tuple = ()  # the NAMEs of the DC currents: a value far from both its neighbours along a bias axis is a spurious solution

    def circuit(self, geometry):
        raise NotImplementedError

    def point(self):
        raise NotImplementedError

    def finish(self, raw, axes, temperature):
        """(quantities, units, scales, floors, descriptions) from raw arrays shaped like the grid."""
        raise NotImplementedError

    def grid_shape(self):
        return tuple(len(values) for _, values, *_ in self.geometry) + tuple(len(values) for _, values, _ in self.bias)

    def thin(self, step=4):
        """A copy for a quick test: the first and last point of every geometry axis, every `step`-th bias point."""
        import copy

        clone = copy.copy(self)
        clone.geometry = [(n, [v[0], v[-1]] if len(v) > 2 else list(v), *rest) for n, v, *rest in self.geometry]
        clone.bias = [(n, list(v[::step]) if len(v) > step else list(v), u) for n, v, u in self.bias]
        return clone

    def geometry_points(self):
        import itertools

        axes = [values for _, values, *_ in self.geometry]
        for combination in itertools.product(*axes):
            yield dict(zip((name for name, *_ in self.geometry), combination))

    def bias_grid(self):
        import itertools

        names = [name for name, *_ in self.bias]
        axes = [values for _, values, _ in self.bias]
        grid = list(itertools.product(*axes))
        return {name: np.array([point[i] for point in grid]) for i, name in enumerate(names)}

    def jobs(self, lib, temperature, options, only_indices=None, chunk_size=CHUNK, override=None):
        """The ngspice jobs: {geometry index: [Job]}."""
        grid = self.bias_grid()
        total = len(next(iter(grid.values())))
        result = {}
        for g, geometry in enumerate(self.geometry_points()):
            wanted = np.arange(total) if only_indices is None else np.asarray(only_indices.get(g, []), dtype=int)
            chunks = [wanted[i : i + chunk_size] for i in range(0, len(wanted), chunk_size)]
            for c, chunk in enumerate(chunks):
                deck = [
                    f"* {self.key} {geometry} T={temperature}",
                    f".lib {lib[0]} {lib[1]}",
                    f".options TEMP={temperature} TNOM=27 {override or self.options or options}",
                    *self.circuit(geometry),
                    ".control",
                    *control({name: values[chunk] for name, values in grid.items()}, chunk, self.point()),
                    ".endc",
                    ".end",
                ]
                result.setdefault(g, []).append(Job(f"{self.key}_{g}_{c}", "\n".join(deck) + "\n", chunk))
        return result


SPIKE_FLOOR = 1e-11  # A: a current below this is no spike, whatever its neighbours (the PSP devices' operating points are good to about 10 pA)


def spikes(current):
    """The isolated spikes of an array of currents shaped (geometry points, *bias axes), along each bias axis: a value
    above SPIKE_FLOOR that is 10 times larger than both its neighbours, or of the opposite sign and at least 0.3 times
    their size, where the two neighbours agree in sign. ngspice sometimes converges a point to a solution that is not the
    device's (a gate current of 3 uA where its neighbours show 2 pA); a smooth device never makes such a point."""
    found = np.zeros(current.shape, dtype=bool)
    for axis in range(1, current.ndim):
        moved = np.moveaxis(current, axis, -1)
        lo, mid, hi = moved[..., :-2], moved[..., 1:-1], moved[..., 2:]
        with np.errstate(invalid="ignore"):
            near = np.maximum(np.abs(lo), np.abs(hi))
            agree = (np.sign(lo) == np.sign(hi)) & (lo != 0)
            large = (np.abs(mid) > 10.0 * near) & (np.abs(mid) > SPIKE_FLOOR)
            flipped = (np.sign(mid) != np.sign(lo)) & (np.abs(mid) > np.maximum(SPIKE_FLOOR, 0.3 * near))
            hit = agree & (large | flipped)
        inner = np.zeros(moved.shape, dtype=bool)
        inner[..., 1:-1] = hit
        found |= np.moveaxis(inner, -1, axis)
    return found


def solve_device(device, lib, temperature, options, processes, workdir, report=print):
    """Runs the device's jobs, retries the points whose operating point failed (in chunks of RETRY_CHUNK, then one by
    one, then one by one with looser solver options: a point that fails inside a long loop may converge alone, and one
    that fails at gmin 1e-18 may converge at 1e-16), re-runs the points whose currents are spikes (`spikes`) with the
    other option sets of REPAIR until they are none, discards what stays one, and returns its Table; what fails is NaN."""
    shape_bias = tuple(len(values) for _, values, _ in device.bias)
    n_bias = int(np.prod(shape_bias))
    n_geometry = int(np.prod([len(values) for _, values, *_ in device.geometry])) if device.geometry else 1
    raw = {name: np.full((n_geometry, n_bias, device.lengths.get(name, 1)), np.nan) for name in device.names}
    seen = np.zeros((n_geometry, n_bias), dtype=bool)
    grid = device.bias_grid()
    applied_names = [f"AX_{name.upper()}" for name in grid]
    wrong = [0]

    def spiky():
        mask = np.zeros((n_geometry,) + shape_bias, dtype=bool)
        for name in device.current_names:
            mask |= spikes(raw[name][:, :, 0].reshape((n_geometry,) + shape_bias))
        return mask.reshape(n_geometry, n_bias)

    def execute(jobs_by_geometry):
        flat = [(g, job) for g, jobs in jobs_by_geometry.items() for job in jobs]
        with concurrent.futures.ThreadPoolExecutor(max_workers=processes) as pool:
            futures = {pool.submit(run_job, job, workdir): (g, job) for g, job in flat}
            for future in concurrent.futures.as_completed(futures):
                g, job = futures[future]
                for index, values in parse_rows(future.result(), device.names + applied_names).items():
                    if index not in job.indices:
                        continue
                    # a point that ran at another bias than the grid's (a malformed vector, say) is a lost point
                    applied = [values.get(f"AX_{name.upper()}", [math.nan])[0] for name in grid]
                    if not all(abs(a - grid[name][index]) <= 2e-5 * max(1.0, abs(grid[name][index])) for a, name in zip(applied, grid)):
                        wrong[0] += 1
                        continue
                    # the loop echoes the bias first: a point whose operating point failed has no current (TJ and the like still print)
                    if math.isnan(values.get(device.names[0], [math.nan])[0]):
                        continue
                    seen[g, index] = True
                    for name in device.names:
                        numbers = values.get(name, [math.nan])[: raw[name].shape[2]]
                        raw[name][g, index, : len(numbers)] = numbers

    execute(device.jobs(lib, temperature, options))
    rescued = 0
    for size, override in ((RETRY_CHUNK, None), (1, None), (1, RESCUE)):
        missing = {g: np.where(~seen[g])[0] for g in range(n_geometry) if not seen[g].all()}
        if not missing:
            break
        count = sum(len(v) for v in missing.values())
        report(f"  {device.key}: {count} points without result, retrying " + ("one by one with looser solver options" if override else f"in chunks of {size}"))
        execute(device.jobs(lib, temperature, options, only_indices=missing, chunk_size=size, override=override))
        if override:
            rescued = count - int((~seen).sum())
    repaired = discarded = 0
    if device.current_names:
        found = spiky()
        total = int(found.sum())
        for override in REPAIR:
            if not found.any():
                break
            if override == (device.options or options):
                continue
            todo = {g: np.where(found[g])[0] for g in range(n_geometry) if found[g].any()}
            keep = {(g, i): {name: raw[name][g, i].copy() for name in device.names} for g, indices in todo.items() for i in indices}
            execute(device.jobs(lib, temperature, options, only_indices=todo, chunk_size=1, override=override))
            found &= spiky()
            for (g, i), row in keep.items():
                if found[g, i]:  # still a spike: what the point was stays, to be judged again by the next option set
                    for name, values in row.items():
                        raw[name][g, i] = values
        discarded = int(found.sum())
        repaired = total - discarded
        for g, i in zip(*np.nonzero(found)):
            for name in device.names:
                raw[name][g, i] = np.nan
            seen[g, i] = False
        if total:
            report(f"  {device.key}: {total} spurious solutions among the currents, {repaired} repaired with other solver options, {discarded} discarded")
    lost = int((~seen).sum())
    if lost:
        report(f"  {device.key}: {lost} of {seen.size} points have no result (NaN)" + (f", {wrong[0]} runs at the wrong bias" if wrong[0] else ""))
    shape = device.grid_shape()
    raw = {name: array.reshape(shape + ((array.shape[2],) if array.shape[2] > 1 else ())) for name, array in raw.items()}
    axes = {name: np.asarray(values, dtype=float) for name, values, *_ in device.geometry}
    axes.update({name: np.asarray(values, dtype=float) for name, values, _ in device.bias})
    axes.update({name: np.asarray(values, dtype=float) for name, values, *_ in device.vector_axes})
    quantities, units, scales, floors, descriptions = device.finish(raw, axes, temperature)
    units = {
        **{name: unit for name, _, unit, *_ in device.geometry}, **{name: unit for name, _, unit in device.bias},
        **{name: unit for name, _, unit, *_ in device.vector_axes}, **units,
    }
    axis_scales = {name: scale for name, _, _, scale in list(device.geometry) + list(device.vector_axes) if scale != "lin"}
    scales = {**axis_scales, **scales}
    attrs = {
        "subckt": device.subckt, "notes": device.notes, "points": int(seen.size), "points_without_result": lost, "points_rescued": rescued,
        "spikes_repaired": repaired, "spikes_discarded": discarded,
    }
    return Table(device.key, axes, quantities, units, scales, floors, descriptions, attrs, size_axes=[name for name, *_ in device.geometry] if device.size_scaling else [])


# ---------------------------------------------------------------------------------------------------
# helpers shared by the families

Q = 1.602176634e-19
K = 1.380649e-23

# the frequencies of the small-signal analyses that the passive devices keep: tag -> frequency
FREQUENCIES = {"1M": 1e6, "1G": 1e9, "10G": 1e10}
# `ac dec 1 1meg 10g` solves at 1 MHz, 10 MHz, 100 MHz, 1 GHz and 10 GHz: the indices of those kept
FREQUENCY_INDEX = {"1M": 0, "1G": 3, "10G": 4}


def echo_line(words):
    """`echo R <k> NAME $&name ...` for the scalars named in lower case after the words."""
    return "echo R $&kk " + " ".join(f"{word} $&{word.lower()}" for word in words)


def _range(start, stop, step):
    count = int(round((stop - start) / step))
    return [round(start + step * i, 6) for i in range(count + 1)]


def _join(*segments):
    values = sorted({round(v, 6) for segment in segments for v in segment})
    return values


# ---------------------------------------------------------------------------------------------------
# bipolar transistors


def _vbe_grid(low, high, step=0.01):
    return _range(low, high, step)


VCE_GRID = _range(0.0, 0.6, 0.05) + _range(0.7, 2.0, 0.1) + [2.2, 2.5]
HBT_NAMES = (
    "IC IB GM GPI GMU GO GX CBE CBC VBEI VBCI PWR TJ FT FMAX".split()
    + [f"Y{i}{j}_100M_{part}".upper() for j in (1, 2) for i in (1, 2, 3) for part in ("re", "im")]
)


class Npn(Device):
    """npn13G2, npn13G2l, npn13G2v: VBIC with self-heating (the 4-terminal subcircuits; the _5t versions
    are the same transistor with the thermal node on a pin)."""

    names = HBT_NAMES
    current_names = ("IC", "IB")

    def __init__(self, key, geometry, vbe_range, valid, notes):
        self.key = self.subckt = key
        self.geometry = geometry
        self.bias = [("vbe", _vbe_grid(*vbe_range), "V"), ("vce", VCE_GRID, "V")]
        self.valid = valid  # (vbe_min, vbe_max, vce_min, vce_max, ic_per_emitter or None)
        self.notes = notes
        self.probe = f"q.xq1.q{key.lower()}"

    def circuit(self, geometry):
        params = f"Nx={int(geometry['nx'])}" + (f" le={geometry['el']:g}u" if "el" in geometry else "")
        return ["VB b 0 0.8", "VC c 0 1.0", "VS bn 0 0", f"Xq1 c b 0 bn {self.subckt} {params}"]

    def point(self):
        p = self.probe
        # f = 1 MHz ... 1 THz, 8 per decade: index 16 is 100 MHz
        lines = [
            "alter vb dc = a_vbe", "alter vc dc = a_vce",
            "alter vb ac = 0", "alter vc ac = 1", "alter vs ac = 0",
            "ac dec 8 1e6 1e12",
            "let b1 = -i(vb)", "let b2 = -i(vc)", "let b3 = -i(vs)",
            "alter vb ac = 1", "alter vc ac = 0",
            "ac dec 8 1e6 1e12",
            "let a1 = -i(vb)", "let a2 = -i(vc)", "let a3 = -i(vs)",
            "let h21m = mag(a2 / a1)",
            "let uu = mag(a2 - ac1.b1)^2 / (4 * (real(a1) * real(ac1.b2) - real(ac1.b1) * real(a2)))",
            "meas ac ftv when h21m=1 cross=last",
            "meas ac fmaxv when uu=1 cross=last",
        ]
        words = ["FT", "FMAX"]
        for name, vector in (("y11", "a1"), ("y21", "a2"), ("y31", "a3"), ("y12", "ac1.b1"), ("y22", "ac1.b2"), ("y32", "ac1.b3")):
            lines.append(f"let {name}_100m_re = real({vector}[16])")
            lines.append(f"let {name}_100m_im = imag({vector}[16])")
            words += [f"{name}_100M_re".upper(), f"{name}_100M_im".upper()]
        lines += [f"let {w.lower()} = {expr}" for w, expr in (
            ("ic", f"abs(@{p}[ic])"), ("ib", f"@{p}[ib]"), ("gm", f"@{p}[gm]"), ("gpi", f"@{p}[gpi]"), ("gmu", f"@{p}[gmu]"),
            ("go", f"-@{p}[go]"), ("gx", f"@{p}[gx]"), ("cbe", f"@{p}[cbe]"), ("cbc", f"@{p}[cbc]"),
            ("vbei", f"@{p}[vbe]"), ("vbci", f"@{p}[vbc]"), ("pwr", f"@{p}[power]"), ("tj", f"@{p}[temp]"))]
        words += "IC IB GM GPI GMU GO GX CBE CBC VBEI VBCI PWR TJ".split()
        # the words FT and FMAX are echoed from the measurement results ftv and fmaxv
        echo = "echo R $&kk FT $&ftv FMAX $&fmaxv " + " ".join(f"{w} $&{w.lower()}" for w in words if w not in ("FT", "FMAX"))
        return lines + [echo]

    def finish(self, raw, axes, temperature):
        return _hbt_quantities(self, raw, axes, temperature, collector_substrate=True)


class Pnp(Device):
    """pnpMPA: a vertical PNP (collector = substrate), Gummel-Poon, one layout (emitter 2 um^2)."""

    key = subckt = "pnpMPA"
    geometry: list = []
    names = [n for n in HBT_NAMES if not n.startswith("Y3") and n not in ("PWR", "TJ")]
    current_names = ("IC", "IB")
    notes = "vertical PNP, emitter area 2 um^2, perimeter 6 um; magnitudes: positive current and voltages in the forward direction"

    def __init__(self):
        self.bias = [("veb", _vbe_grid(0.30, 0.95), "V"), ("vec", _range(0.0, 0.3, 0.05) + [0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0], "V")]
        self.valid = None
        self.probe = "q.xq1.qpnpmpa"

    def circuit(self, geometry):
        return ["VC c 0 0", "VE e 0 1", "VB b 0 0.3", "Xq1 c b e pnpMPA"]

    def point(self):
        p = self.probe
        lines = [
            "let vbx = a_vec - a_veb", "alter ve dc = a_vec", "alter vb dc = vbx",
            "alter vb ac = 0", "alter vc ac = 1", "alter ve ac = 0",
            "ac dec 8 1e6 1e12",
            "let b1 = -i(vb)", "let b2 = -i(vc)",
            "alter vb ac = 1", "alter vc ac = 0",
            "ac dec 8 1e6 1e12",
            "let a1 = -i(vb)", "let a2 = -i(vc)",
            "let h21m = mag(a2 / a1)",
            "let uu = mag(a2 - ac1.b1)^2 / (4 * (real(a1) * real(ac1.b2) - real(ac1.b1) * real(a2)))",
            "meas ac ftv when h21m=1 cross=last",
            "meas ac fmaxv when uu=1 cross=last",
        ]
        words = []
        for name, vector in (("y11", "a1"), ("y21", "a2"), ("y12", "ac1.b1"), ("y22", "ac1.b2")):
            lines.append(f"let {name}_100m_re = real({vector}[16])")
            lines.append(f"let {name}_100m_im = imag({vector}[16])")
            words += [f"{name}_100M_re".upper(), f"{name}_100M_im".upper()]
        lines += [f"let {w.lower()} = {expr}" for w, expr in (
            ("ic", f"abs(@{p}[ic])"), ("ib", f"abs(@{p}[ib])"), ("gm", f"@{p}[gm]"), ("gpi", f"@{p}[gpi]"), ("gmu", f"@{p}[gmu]"),
            ("go", f"@{p}[go]"), ("gx", f"@{p}[gx]"), ("cbe", f"@{p}[cpi]"), ("cbc", f"@{p}[cmu]"),
            ("vbei", f"@{p}[vbe]"), ("vbci", f"@{p}[vbc]"))]
        words += "IC IB GM GPI GMU GO GX CBE CBC VBEI VBCI".split()
        echo = "echo R $&kk FT $&ftv FMAX $&fmaxv " + " ".join(f"{w} $&{w.lower()}" for w in words)
        return lines + [echo]

    def finish(self, raw, axes, temperature):
        return _hbt_quantities(self, raw, axes, temperature, collector_substrate=False)


def _hbt_quantities(device, raw, axes, temperature, collector_substrate):
    omega = 2 * math.pi * 1e8
    q = {}
    units, scales, floors, descriptions = {}, {}, {}, {}

    def add(name, array, unit, text, scale="lin", floor=None):
        q[name] = np.asarray(array, dtype=float)
        units[name] = unit
        descriptions[name] = text
        if scale != "lin":
            scales[name] = scale
        if floor is not None:
            floors[name] = floor

    ic, ib = raw["IC"], raw["IB"]
    add("ic", ic, "A", "collector current into the collector terminal", "slog", 1e-15)
    add("ib", ib, "A", "base current into the base terminal", "slog", 1e-15)
    add("vbei", raw["VBEI"], "V", "internal base-emitter junction voltage (after the base resistance)")
    add("vbci", raw["VBCI"], "V", "internal base-collector junction voltage")
    if "TJ" in raw:
        add("tj", raw["TJ"], "C", "device temperature including self-heating")
        add("power", raw["PWR"], "W", "power dissipated in the transistor")
    for name, text in (
        ("gm", "transconductance dIc/dVbe of the model (isothermal)"),
        ("gpi", "base-emitter conductance dIb/dVbe"),
        ("gmu", "base-collector conductance"),
        ("go", "output conductance (positive); isothermal, the DC slope of ic along vce adds self-heating"),
        ("gx", "conductance of the intrinsic base resistance (the extrinsic one is constant, see notes)"),
    ):
        add(name, raw[name.upper()], "S", text, "slog", 1e-12)
    add("cbe", raw["CBE"], "F", "intrinsic base-emitter capacitance (depletion and diffusion)")
    add("cbc", raw["CBC"], "F", "intrinsic base-collector capacitance")
    add("ft", raw["FT"], "Hz", "transition frequency: |h21| = 1 (collector AC-shorted), the last crossing from 1 MHz to 1 THz; NaN when it does not cross")
    add("fmax", raw["FMAX"], "Hz", "maximum frequency of oscillation: Mason's unilateral gain U = 1, the last crossing from 1 MHz to 1 THz; NaN when it does not cross")
    ports = (1, 2, 3) if collector_substrate else (1, 2)
    for i in ports:
        for j in (1, 2):
            tag = f"y{i}{j}_100M"
            re_, im_ = raw[f"Y{i}{j}_100M_RE"], raw[f"Y{i}{j}_100M_IM"]
            add(f"{tag}_re", re_, "S", f"Re y{i}{j} at 100 MHz (ports base 1, collector 2" + (", substrate 3" if collector_substrate else "") + "; emitter and the others AC grounded)")
            add(f"{tag}_im", im_, "S", f"Im y{i}{j} at 100 MHz")
    y11i, y12i, y22i = raw["Y11_100M_IM"], raw["Y12_100M_IM"], raw["Y22_100M_IM"]
    add("cin", y11i / omega, "F", "input capacitance Im(y11)/w at 100 MHz, collector and emitter AC grounded")
    add("cmu_x", -y12i / omega, "F", "base-collector capacitance at the terminals, -Im(y12)/w at 100 MHz (intrinsic plus extrinsic)")
    add("cpi_x", (y11i + y12i) / omega, "F", "base-emitter capacitance at the terminals, Im(y11 + y12)/w at 100 MHz (intrinsic plus extrinsic)")
    add("cout", y22i / omega, "F", "output capacitance Im(y22)/w at 100 MHz, base and emitter AC grounded")
    add("sic", 2 * Q * np.abs(ic), "A^2/Hz", "collector current shot noise density 2 q Ic", "log")
    add("sib", 2 * Q * np.abs(ib), "A^2/Hz", "base current shot noise density 2 q Ib", "log")
    if device.valid is not None:
        vbe_min, vbe_max, vce_min, vce_max, per_emitter = device.valid
        vbe = axes["vbe"].reshape([-1 if i == len(axes) - 2 else 1 for i in range(len(axes))])
        vce = axes["vce"].reshape([-1 if i == len(axes) - 1 else 1 for i in range(len(axes))])
        ok = (vbe >= vbe_min) & (vbe <= vbe_max) & (vce >= vce_min) & (vce <= vce_max)
        if per_emitter is not None:
            nx = axes["nx"].reshape([-1] + [1] * (len(axes) - 1))
            ok = ok & (np.abs(ic) <= per_emitter * nx)
        add("valid", np.broadcast_to(ok, ic.shape).astype(float), "", "1 where the model is within the range its card documents (voltage window, and for npn13G2 Ic < 3 mA per emitter)")
    return q, units, scales, floors, descriptions


def hbt_devices():
    return [
        Npn("npn13G2", [("nx", list(range(1, 11)), "", "lin")], (0.45, 1.00),
            (0.65, 0.96, 0.4, 2.0, 3e-3),
            "VBIC level 9, emitter Nx x (0.07 x 0.9) um^2, Nx = 1..10; documented range: Ic < 3 mA x Nx, VBE 0.65..0.96 V, VCE 0.4..2.0 V, BVCEO 1.6 V"),
        Npn("npn13G2l", [("nx", [1, 2, 3, 4], "", "lin"), ("el", _range(1.0, 2.5, 0.25), "um", "lin")], (0.45, 1.00),
            (0.65, 0.96, 0.4, 2.0, None),
            "VBIC level 9, emitter Nx x (0.07 x El) um^2, Nx = 1..4, El = 1..2.5 um; documented range: VBE 0.65..0.96 V, VCE 0.4..2.0 V, BVCEO 1.6 V"),
        Npn("npn13G2v", [("nx", [1, 2, 3, 4], "", "lin"), ("el", _range(1.0, 5.0, 0.5), "um", "lin")], (0.45, 0.90),
            (0.65, 0.84, 0.8, 2.3, None),
            "VBIC level 9, emitter Nx x (0.12 x El) um^2, Nx = 1..4, El = 1..5 um; documented range: VBE 0.65..0.84 V, VCE 0.8..2.3 V, BVCEO 2.5 V"),
        Pnp(),
    ]



# ---------------------------------------------------------------------------------------------------
# noise of the bipolar transistors, as the four numbers of the chain representation
#
# A noisy two-port is a noiseless one with a voltage source en in series and a current source in in
# parallel at its input. With the source impedance Zs = R + jX the noise referred to the source's EMF is
#     Sv = Sen + |Zs|^2 Sin + 2 (R Cr + X Ci) + 4 k T R,        Sen = <|en|^2>, Sin = <|in|^2>, C = <en in*>
# (the last term is the source's own). ngspice's noise analysis gives Sv for any Zs, so Sen, Sin, Cr and Ci
# follow from runs with different source impedances: a weighted least-squares fit (relative error of Sv) over
# NOISE_RUNS, whose resistances span 0.01 ohm to 5 V / Ib: each of the four terms dominates Sv for some of them,
# which a few runs at 50 ohm cannot do for the correlation Cr, a millionth of Sv at low current. The collector is
# held at its DC voltage and the noise current in it is read by an ideal transimpedance amplifier.
# Fmin, Rn, Zopt and the noise figure for any source follow (see Table.noise_figure).

NOISE_FREQUENCIES = np.logspace(0, 11, 56)  # 5 per decade, 1 Hz to 100 GHz
NOISE_REACTIVE_FIRST = 40  # index of 100 MHz: the runs with an inductor start there; below, Ci is taken as 0
# (source resistance in ohm, inductance in H): None is 5 V / Ib; a resistance above that is held there, so that the
# voltage Ib R that the bias compensates stays 5 V at most
NOISE_RUNS = [(0.01, 0.0), (100.0, 0.0), (1e3, 0.0), (1e4, 0.0), (1e5, 0.0), (None, 0.0), (1e3, 100e-9), (1e5, 10e-6)]
T0 = 290.0  # K, the reference temperature of the noise figure


class BipolarNoise(Device):
    """RF noise parameters of a bipolar transistor over (geometry, bias, frequency), for the table of
    `base` (an Npn or the Pnp); a coarser bias grid than the main table, whose points it contains."""

    size_scaling = False  # Sen, Sin and the correlation scale with the size in other ways, and the sizes are discrete devices

    def __init__(self, base, bias):
        self.base = base
        self.key = f"{base.key}_noise"
        self.subckt, self.geometry, self.probe, self.bias = base.subckt, base.geometry, base.probe, bias
        self.names = ["IB"] + [f"S{j}" for j in range(len(NOISE_RUNS))]
        self.current_names = ("IB",)
        self.lengths = {f"S{j}": len(NOISE_FREQUENCIES) - (NOISE_REACTIVE_FIRST if inductance else 0) for j, (_, inductance) in enumerate(NOISE_RUNS)}
        self.vector_axes = [("f", list(NOISE_FREQUENCIES), "Hz", "log")]
        self.notes = (
            f"noise parameters of {base.key}: Sen, Sin, Cr, Ci of the chain representation and the quantities that follow from them; "
            "the bias is that of the base lead with a source impedance of 0 ohm; below 100 MHz Ci is taken as 0; NaN where the fit is "
            "not physical (|C|^2 > 1.05 Sen Sin), at the lowest currents. " + base.notes
        )

    def point(self):
        p, pnp = self.probe, isinstance(self.base, Pnp)
        target = "(a_vec - a_veb)" if pnp else "a_vbe"
        lines = ["alter ve dc = a_vec"] if pnp else ["alter vc dc = a_vce"]
        lines += [f"alter vbb dc = {target}", "alter rs = 0.01", "alter ls = 1e-15", "op", f"let ibv = @{p}[ib]", "echo R $&kk IB $&ibv"]
        for run, (resistance, inductance) in enumerate(NOISE_RUNS):
            first = NOISE_FREQUENCIES[NOISE_REACTIVE_FIRST] if inductance else 1.0
            lines += [f"let ibv = @{p}[ib]", "let rbig = 5 / abs(ibv)"]
            lines.append("let rr = rbig" if resistance is None else f"let rr = ({resistance:g} + rbig - abs({resistance:g} - rbig)) / 2")
            lines += [
                "alter rs = rr", f"alter ls = {inductance or 1e-15:g}", f"alter vbb dc = {target} + ibv * rr",
                f"noise v(nz) vin dec 5 {first:g} 1e11", f"let s{run} = noise{2 * run + 1}.inoise_spectrum^2", f"echo R $&kk S{run} $&s{run}",
            ]
        return lines

    def finish(self, raw, axes, temperature):
        thermal = 4 * K * (temperature + 273.15)
        ib = raw["IB"]
        rbig = 5 / np.abs(ib)
        runs = len(NOISE_RUNS)
        freqs = NOISE_FREQUENCIES
        resistance = np.stack([rbig if r is None else np.minimum(r, rbig) for r, _ in NOISE_RUNS], axis=-1)  # (..., runs)
        inductance = np.array([l for _, l in NOISE_RUNS])
        reactance = 2 * math.pi * freqs[None, :] * inductance[:, None]  # (runs, frequencies); 0 for the resistive runs
        measured = np.full(ib.shape + (runs, len(freqs)), np.nan)
        for j, (_, l) in enumerate(NOISE_RUNS):
            values = raw[f"S{j}"]
            measured[..., j, len(freqs) - values.shape[-1] :] = values
        r3 = resistance[..., :, None]  # (..., runs, 1)
        y = measured - thermal * r3
        columns = np.stack(
            [np.ones_like(y), r3**2 + reactance**2 + 0 * y, 2 * r3 + 0 * y, 2 * reactance + 0 * y], axis=-3
        )  # (..., 4, runs, frequencies): Sen, Sin, Cr, Ci
        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.where(np.isfinite(measured) & (measured > 0), 1.0 / measured, 0.0)
        weighted = columns * weight[..., None, :, :]
        weighted = np.where(np.isfinite(weighted), weighted, 0.0)
        norm = np.sqrt((weighted**2).sum(axis=-2))  # (..., 4, frequencies)
        norm = np.where(norm == 0, 1.0, norm)
        scaled = weighted / norm[..., :, None, :]
        normal = np.einsum("...kjf,...ljf->...fkl", scaled, scaled) + 1e-10 * np.eye(4)
        rhs = np.einsum("...kjf,...jf->...fk", scaled, np.where(weight > 0, weight * y, 0.0))
        solution = np.linalg.solve(normal, rhs[..., None])[..., 0] / np.moveaxis(norm, -2, -1)  # (..., frequencies, 4)
        sen, sin_, cr, ci = (solution[..., k] for k in range(4))
        enough = (weight > 0).sum(axis=-2) >= 4
        enough_hf = (weight > 0).sum(axis=-2) >= 5
        unphysical = (cr**2 + ci**2 > 1.05 * sen * sin_) | (sen <= 0) | (sin_ <= 0) | ~enough
        unphysical[..., NOISE_REACTIVE_FIRST:] |= ~enough_hf[..., NOISE_REACTIVE_FIRST:]
        for array in (sen, sin_, cr, ci):
            array[unphysical] = np.nan
        reference = K * T0
        with np.errstate(divide="ignore", invalid="ignore"):
            ropt = np.sqrt(np.maximum(sen * sin_ - ci**2, 0.0)) / sin_
            xopt = -ci / sin_
            fmin = 1 + (ropt * sin_ + cr) / (2 * reference)
            nf50 = 1 + (sen + 2500 * sin_ + 100 * cr) / (4 * reference * 50)
            nfmin_db, nf50_db = 10 * np.log10(fmin), 10 * np.log10(nf50)
        q, units, scales, floors, descriptions = {}, {}, {}, {}, {}

        def add(name, array, unit, text, scale="lin", floor=None):
            q[name] = np.asarray(array, dtype=float)
            units[name] = unit
            descriptions[name] = text
            if scale != "lin":
                scales[name] = scale
            if floor is not None:
                floors[name] = floor

        add("ib", np.broadcast_to(raw["IB"][..., None], sen.shape), "A", "base current into the base terminal at the bias point (the same at every frequency)", "slog", 1e-15)
        add("sen", sen, "V^2/Hz", "equivalent input noise voltage density <|en|^2> (series with the base lead)", "log")
        add("sin", sin_, "A^2/Hz", "equivalent input noise current density <|in|^2> (shunt at the input)", "log")
        add("cr", cr, "V*A/Hz", "real part of the correlation <en in*>", "slog", 1e-30)
        add("ci", ci, "V*A/Hz", "imaginary part of the correlation <en in*>; 0 below 100 MHz", "slog", 1e-30)
        add("nfmin", nfmin_db, "dB", "minimum noise figure, T0 = 290 K: 1 + (Ropt Sin + Cr) / (2 k T0)")
        add("rn", sen / (4 * reference), "ohm", "noise resistance Sen / (4 k T0)", "log")
        add("ropt", ropt, "ohm", "real part of the optimum source impedance, sqrt(Sen Sin - Ci^2) / Sin", "log")
        add("xopt", xopt, "ohm", "imaginary part of the optimum source impedance, -Ci / Sin", "slog", 1e-3)
        add("nf50", nf50_db, "dB", "noise figure with a 50 ohm source resistor")
        if self.base.valid is not None:
            vbe_min, vbe_max, vce_min, vce_max, _ = self.base.valid
            names = list(axes)
            vbe = axes["vbe"].reshape([-1 if n == "vbe" else 1 for n in names])
            vce = axes["vce"].reshape([-1 if n == "vce" else 1 for n in names])
            ok = (vbe >= vbe_min) & (vbe <= vbe_max) & (vce >= vce_min) & (vce <= vce_max)
            add("valid", np.broadcast_to(ok, sen.shape).astype(float), "", "1 where VBE and VCE are within the range the model card documents (its current limit is not checked here)")
        return q, units, scales, floors, descriptions

    def circuit(self, geometry):
        raise NotImplementedError



class NpnNoise(BipolarNoise):
    def circuit(self, geometry):
        params = f"Nx={int(geometry['nx'])}" + (f" le={geometry['el']:g}u" if "el" in geometry else "")
        return [
            "VBB bbb 0 0.8", "RS bbb y 0.01", "LS y x 1e-15", "VIN x b dc 0 ac 1", "VC c 0 1", "VS bn 0 0", f"Hc nz 0 VC {NOISE_GAIN:g}",
            f"Xq1 c b 0 bn {self.subckt} {params}",
        ]


class PnpNoise(BipolarNoise):
    def circuit(self, geometry):
        return ["VBB bbb 0 0.3", "RS bbb y 0.01", "LS y x 1e-15", "VIN x b dc 0 ac 1", "VC c 0 0", "VE e 0 1", f"Hc nz 0 VC {NOISE_GAIN:g}", "Xq1 c b e pnpMPA"]


def hbt_noise_devices():
    """The noise tables: the bias grid of every table is every second 10 mV step of the main one from 0.5 V and four collector voltages."""
    result = []
    for base in hbt_devices():
        if isinstance(base, Pnp):
            bias = [("veb", _vbe_grid(0.40, 0.95, 0.025), "V"), ("vec", [0.5, 1.0, 2.0], "V")]
            result.append(PnpNoise(base, bias))
        else:
            top = base.bias[0][1][-1]
            bias = [("vbe", _vbe_grid(0.50, top, 0.02), "V"), ("vce", [0.6, 1.0, 1.5, 2.0], "V")]
            noise = NpnNoise(base, bias)
            noise.geometry = [(name, values[::2] if name == "el" else values, *rest) for name, values, *rest in base.geometry]  # every second emitter length
            result.append(noise)
    return result


def hbt_all_devices():
    return hbt_devices() + hbt_noise_devices()


# ---------------------------------------------------------------------------------------------------
# devices with voltage-driven terminals: capacitors, varactor, clamps, diodes

NOISE_GAIN = 1e6  # ohms of the ideal transimpedance amplifier that turns a port's short-circuit noise current into a voltage
# `noise ... dec 1 1 1e10` solves at 1 Hz, 10 Hz ... 10 GHz: the indices kept
NOISE_INDEX = {"1": 0, "1k": 3, "1M": 6, "1G": 9, "10G": 10}


class Passive(Device):
    """A device whose terminals are driven by voltage sources: the DC current into each terminal, the
    admittances Y(row, column) at 1 MHz, 1 GHz and 10 GHz (the column's terminal driven, every other
    AC grounded), and the short-circuit noise current density of chosen terminals at 1 Hz, 1 kHz, 1 MHz,
    1 GHz and 10 GHz (an ideal transimpedance amplifier reads the current of the terminal's source, so the
    other terminals and the terminal itself are AC shorted)."""

    def __init__(self, key, subckt, pins, instance, geometry, bias, bias_map, drives, y_pairs, noise_pins, notes, main=None, derive=None):
        self.key, self.subckt, self.pins = key, subckt, list(pins)
        self.instance, self.geometry, self.bias, self.bias_map = instance, geometry, bias, bias_map
        self.drives, self.y_pairs, self.noise_pins = list(drives), list(y_pairs), list(noise_pins)
        self.notes, self.main, self.derive = notes, main, derive
        self.names = (
            [f"I_{p}".upper() for p in self.pins]
            + [f"Y_{r}_{c}_{t}_{part}".upper() for r, c in self.y_pairs for t in FREQUENCIES for part in ("re", "im")]
            + [f"SN_{p}_{t}".upper() for p in self.noise_pins for t in NOISE_INDEX]
        )
        self.current_names = tuple(f"I_{p}".upper() for p in self.pins)

    def circuit(self, geometry):
        lines = [f"V{p} {p} 0 0" for p in self.pins]
        lines += [f"H{p} nz_{p} 0 V{p} {NOISE_GAIN:g}" for p in self.noise_pins]
        lines.append(f"X1 {' '.join(self.pins)} {self.subckt} {self.instance(geometry)}")
        return lines

    def point(self):
        lines = []
        names = "|".join(name for name, _, _ in self.bias)
        for pin, expression in self.bias_map.items():
            expression = re.sub(rf"\b({names})\b", r"a_\1", expression)
            lines += [f"let b_{pin} = {expression}", f"alter v{pin} dc = b_{pin}"]
        lines += ["op"] + [f"let i_{p} = -i(v{p})" for p in self.pins]
        lines.append(echo_line([f"I_{p}".upper() for p in self.pins]))
        # the noise runs come first: ngspice numbers the plot of the n-th noise run noise<2n-1> only while no AC plot exists
        for number_, pin in enumerate(self.noise_pins):
            lines += [f"alter v{p} ac = {1 if p == pin else 0}" for p in self.pins]
            lines += [f"noise v(nz_{pin}) v{pin} dec 1 1 1e10", f"let sn_{pin} = noise{2 * number_ + 1}.onoise_spectrum^2 / {NOISE_GAIN**2:g}"]
            words = []
            for tag, index in NOISE_INDEX.items():
                lines.append(f"let sn_{pin}_{tag} = sn_{pin}[{index}]")
                words.append(f"SN_{pin}_{tag}".upper())
            lines.append(echo_line(words))
        for drive in self.drives:
            lines += [f"alter v{p} ac = {1 if p == drive else 0}" for p in self.pins]
            lines.append("ac dec 1 1meg 10g")
            words = []
            for row, column in self.y_pairs:
                if column != drive:
                    continue
                lines.append(f"let yy_{row} = -i(v{row})")
                for tag, index in FREQUENCY_INDEX.items():
                    name = f"y_{row}_{column}_{tag}"
                    lines += [f"let {name}_re = real(yy_{row}[{index}])", f"let {name}_im = imag(yy_{row}[{index}])"]
                    words += [f"{name}_re".upper(), f"{name}_im".upper()]
            lines.append(echo_line(words))
        return lines

    def finish(self, raw, axes, temperature):
        q, units, scales, floors, descriptions = {}, {}, {}, {}, {}

        def add(name, array, unit, text, scale="lin", floor=None):
            q[name] = np.asarray(array, dtype=float)
            units[name] = unit
            descriptions[name] = text
            if scale != "lin":
                scales[name] = scale
            if floor is not None:
                floors[name] = floor

        for pin in self.pins:
            add(f"i_{pin}", raw[f"I_{pin}".upper()], "A", f"DC current into terminal {pin}", "slog", 1e-18)
        for row, column in self.y_pairs:
            for tag in FREQUENCIES:
                for part in ("re", "im"):
                    add(f"y_{row}_{column}_{tag}_{part}", raw[f"Y_{row}_{column}_{tag}_{part}".upper()], "S",
                        f"{part} of the admittance Y({row},{column}) at {tag}Hz: current into {row} per volt at {column}, the other terminals AC grounded")
        for pin in self.noise_pins:
            for tag in NOISE_INDEX:
                add(f"sn_{pin}_{tag}", raw[f"SN_{pin}_{tag}".upper()], "A^2/Hz", f"noise current density of terminal {pin} at {tag}Hz, the other terminals AC grounded", "slog", 1e-35)
        if self.main:
            for tag, frequency in FREQUENCIES.items():
                re_, im_ = q[f"y_{self.main}_{self.main}_{tag}_re"], q[f"y_{self.main}_{self.main}_{tag}_im"]
                add(f"c_{tag}", im_ / (2 * math.pi * frequency), "F", f"capacitance Im(Y)/w of terminal {self.main} at {tag}Hz (parallel equivalent)")
                add(f"g_{tag}", re_, "S", f"conductance Re(Y) of terminal {self.main} at {tag}Hz (parallel equivalent)", "slog", 1e-18)
                with np.errstate(divide="ignore", invalid="ignore"):
                    add(f"q_{tag}", np.where(re_ > 0, im_ / re_, np.nan), "", f"quality factor Im(Y)/Re(Y) at {tag}Hz where Re(Y) > 0", "log")
        if self.derive:
            self.derive(q, add, axes)
        return q, units, scales, floors, descriptions


def moscap_devices():
    sizes = [1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20, 30]  # the channel's resistance and the threshold shift with the size make C, G and the noise non-additive: the grid is dense
    voltage = _range(-1.5, 1.5, 0.025)
    note = "PSP 103.6 with the gate between G and the well/substrate terminal; w and l 1..30 um; V = V(G) - V(%s)"
    result = []
    for key, other in (("sg13_moscap_n", "sub"), ("sg13_moscap_p", "nw")):
        result.append(Passive(
            key, key, ["g", other], lambda g: f"w={g['w']:g}u l={g['l']:g}u", [("w", sizes, "um", "lin"), ("l", sizes, "um", "lin")],
            [("v", voltage, "V")], {"g": "v"}, ["g"], [("g", "g")], ["g"], note % other.upper(), main="g"))
    return result


def varactor_devices():
    def derive(q, add, axes):
        for tag, frequency in FREQUENCIES.items():
            w = 2 * math.pi * frequency
            diff = (q[f"y_g1_g1_{tag}_re"] - q[f"y_g2_g1_{tag}_re"]) / 2 + 1j * (q[f"y_g1_g1_{tag}_im"] - q[f"y_g2_g1_{tag}_im"]) / 2
            add(f"c_diff_{tag}", diff.imag / w, "F", f"capacitance of G1 to G2 (W AC grounded, the pair driven differentially) at {tag}Hz: Im(Y1)/w, Y1 = (y11 - y21)/2")
            add(f"g_diff_{tag}", diff.real, "S", f"conductance of G1 to G2 at {tag}Hz, Re(Y1)", "slog", 1e-18)
            with np.errstate(divide="ignore", invalid="ignore"):
                add(f"q_diff_{tag}", np.where(diff.real > 0, diff.imag / diff.real, np.nan), "", f"quality factor Im(Y1)/Re(Y1) of the differential varactor at {tag}Hz", "log")

    pins = ["g1", "w", "g2", "bn"]
    pairs = [("g1", "g1"), ("g2", "g1"), ("w", "g1"), ("g1", "w"), ("g2", "w"), ("w", "w")]
    return [Passive(
        "sg13_hv_svaricap", "sg13_hv_svaricap", pins,
        lambda g: f"l={g['l']:g}u w={g['w']:g}u Nx={int(g['nx'])}",
        [("l", [0.3, 0.8], "um", "lin"), ("w", [3.74, 9.74], "um", "lin"), ("nx", [1, 2, 3, 4, 5, 6, 8, 10], "", "lin")],
        [("vgw", _range(-3.3, 3.3, 0.1), "V"), ("vw", [0.0, 1.65, 3.3], "V")],
        {"g1": "vw + vgw", "g2": "vw + vgw", "w": "vw"}, ["g1", "w"], pairs, ["g1", "w"],
        "mosvar accumulation/inversion varactor, two gates G1 and G2 on one n-well W, substrate bn at 0 V; gates at the same DC voltage "
        "vgw above the well, the well vw above the substrate. The two gates are identical, so Y(G2,G2) = Y(G1,G1) and Y(G1,G2) = Y(G2,G1)",
        main=None, derive=derive)]


def esd_clamp_devices():
    return [Passive(
        key, key, ["vdd", "vss"], lambda g: "", [], [("v", _range(-1.5, 5.0, 0.05), "V")], {"vdd": "v"}, ["vdd"], [("vdd", "vdd")], ["vdd"],
        "gate-grounded NMOS clamp (PSP, W = 168 um, L = 0.36 um), drain at VDD, gate/source/bulk at VSS; "
        "the model has no snapback; V = V(VDD) - V(VSS); scale with the multiplier m by multiplying currents, admittances and noise", main="vdd")
        for key in ("nmoscl_2", "nmoscl_4")]


def _diode_bias():
    # the breakdown wall rises six decades in 0.4 V and moves 1.4 V with the temperature: 20 mV steps over its whole range keep
    # the interpolation error of I below 2 % and of G below 6 % (50 mV steps gave 10 % and 22 %)
    return _join(_range(-13, -10.5, 0.02), _range(-10.5, -1, 0.5), _range(-1, 0.5, 0.05), _range(0.5, 1.0, 0.025))


def diode_devices():
    sizes = [0.48, 0.78, 1.2, 2, 3, 5, 8, 12, 20, 30, 50, 100]
    result = []
    for key, text in (("dantenna", "n+ in p-substrate: anode = substrate, cathode = n+"), ("dpantenna", "p+ in n-well: anode = p+, cathode = n-well")):
        result.append(Passive(
            key, key, ["a", "k"], lambda g: f"l={g['l']:g}u w={g['w']:g}u", [("l", sizes, "um", "lin"), ("w", sizes, "um", "lin")],
            [("v", _diode_bias(), "V")], {"a": "v"}, ["a"], [("a", "a")], ["a"],
            f"{text}; area, perimeter and corner diodes in parallel; reverse direction only is modelled for breakdown; V = V(anode) - V(cathode); l, w 0.48 .. 100 um", main="a"))
    isolation = [3, 5, 10, 20, 30, 50, 100]  # the inner junction's area is (w - 2.1 um)(l - 2.1 um): below 3 um it is not a device and its operating point fails
    result.append(Passive(
        "dpwdnw", "dpwdnw", ["a", "k"], lambda g: f"l={g['l']:g}u w={g['w']:g}u", [("l", isolation, "um", "lin"), ("w", isolation, "um", "lin")],
        [("v", _join(_range(-9.7, -9.0, 0.02), _range(-9, -1, 0.5), _range(-1, 0.5, 0.05), _range(0.5, 1.0, 0.025)), "V")], {"a": "v"}, ["a"], [("a", "a")], ["a"],
        "inner junction of isolbox: p-well isosub (anode) to deep n-well (cathode); xd = 0, mf = 1; V = V(isosub) - V(NWell)", main="a"))
    result.append(Passive(
        "ddnwpsub", "ddnwpsub", ["k", "a"], lambda g: f"l={g['l']:g}u w={g['w']:g}u", [("l", isolation, "um", "lin"), ("w", isolation, "um", "lin")],
        [("v", _join(_range(-14, -11.5, 0.02), _range(-11.5, -1, 0.5), _range(-1, 0.5, 0.05), _range(0.5, 1.0, 0.025)), "V")], {"a": "v"}, ["a"], [("a", "a")], ["a"],
        "outer junction of isolbox: p-substrate bn (anode) to deep n-well (cathode); xd = 0, mf = 1; V = V(bn) - V(NWell)", main="a"))
    counts = [1, 2, 4, 6, 8, 10]
    result.append(Passive(
        "schottky_nbl1", "schottky_nbl1", ["a", "c", "s"], lambda g: f"Nx={int(g['nx'])} Ny={int(g['ny'])}",
        [("nx", counts, "", "lin"), ("ny", counts, "", "lin")],
        [("vac", _join(_range(-5, -1, 0.5), _range(-1, 0.4, 0.05), _range(0.4, 1.0, 0.025)), "V"), ("vcs", [0.0, 1.2, 3.3], "V")],
        {"c": "vcs", "a": "vcs + vac"}, ["a", "c"], [("a", "a"), ("c", "a"), ("a", "c"), ("c", "c")], ["a", "c"],
        "Schottky diode on n-buried layer, l = 1 um, w = 0.3 um per cell, Nx x Ny cells; anode A, cathode C, substrate S at 0 V; "
        "vac = V(A) - V(C), vcs = V(C) - V(S); the corners scale the saturation current and the flicker coefficient", main="a"))
    supplies = [0.0, 1.2, 1.8, 2.5, 3.3, 5.0]
    for rating in ("2kv", "4kv"):
        result.append(Passive(
            f"diodevdd_{rating}", f"diodevdd_{rating}", ["vdd", "pad", "vss"], lambda g: "",
            [], [("vpd", _join(_range(-13, -10.5, 0.02), _range(-10.5, -1.5, 0.5), _range(-1.5, 2.0, 0.05)), "V"), ("vdd", supplies, "V")],
            {"vdd": "vdd", "pad": "vdd + vpd"}, ["pad", "vdd"], [("pad", "pad"), ("vdd", "pad"), ("pad", "vdd"), ("vdd", "vdd")], ["pad", "vdd"],
            "ESD diode from PAD up to VDD (anode PAD) with the substrate diode VSS to VDD; VSS at 0 V; vpd = V(PAD) - V(VDD), vdd = V(VDD) - V(VSS)", main="pad"))
        result.append(Passive(
            f"diodevss_{rating}", f"diodevss_{rating}", ["vdd", "pad", "vss"], lambda g: "",
            [], [("vpad", _join(_range(-3, -1.5, 0.05), _range(-1.5, 0.5, 0.05), _range(0.5, 10.5, 0.5), _range(10.5, 13, 0.02)), "V"), ("vdd", supplies, "V")],
            {"vdd": "vdd", "pad": "vpad"}, ["pad", "vdd"], [("pad", "pad"), ("vdd", "pad"), ("pad", "vdd"), ("vdd", "vdd")], ["pad", "vdd"],
            "ESD diode from VSS up to PAD (anode VSS) with the substrate diode VSS to VDD; VSS at 0 V; vpad = V(PAD) - V(VSS), vdd = V(VDD) - V(VSS)", main="pad"))
    return result


# ngspice's defaults (gmin 1e-12 S across every junction) put 1 pA at 1 V into every leakage; the bipolar transistors and
# diodes run with gmin and abstol of 1e-18, the MOS capacitors (PSP, whose operating points stall at reltol 1e-4 and -40 C)
# with 1e-15, and the varactor and the clamps (whose operating points stall at 125 C below gmin 1e-12) with ngspice's defaults
TIGHT = "gmin=1e-18 abstol=1e-18 reltol=1e-4"
MEDIUM = "gmin=1e-15 abstol=1e-15 reltol=1e-3"
DEFAULT = "reltol=1e-3"
# the option sets that re-run a point whose current is a spike, in this order (the one a device ran with is skipped): each makes its
# own isolated bad points, so a point bad in one is usually good in the next
REPAIR = (TIGHT, MEDIUM, DEFAULT, RESCUE)

FAMILIES = {
    "hbt": {
        "corners": {"typ": ("cornerHBT.lib", "hbt_typ"), "bcs": ("cornerHBT.lib", "hbt_bcs"), "wcs": ("cornerHBT.lib", "hbt_wcs")},
        "devices": hbt_all_devices,
        "title": "SiGe HBT",
        "options": TIGHT,
    },
    "moscap": {"corners": {"tt": ("cornerMOSCAP.lib", "moscap_tt")}, "devices": moscap_devices, "title": "MOS capacitor", "options": MEDIUM},
    "varactor": {
        "corners": {c: ("cornerMOShv.lib", f"mos_{c}") for c in ("tt", "ss", "ff", "sf", "fs")}, "devices": varactor_devices,
        "title": "HV MOS varactor", "options": DEFAULT,
    },
    "esd_clamp": {
        "corners": {c: ("cornerMOSlv.lib", f"mos_{c}") for c in ("tt", "ss", "ff", "sf", "fs")}, "devices": esd_clamp_devices,
        "title": "ESD NMOS clamp", "options": DEFAULT,
    },
    "diode": {"corners": {c: ("cornerDIO.lib", f"dio_{c}") for c in ("tt", "ss", "ff")}, "devices": diode_devices, "title": "diodes", "options": TIGHT},
}


# ---------------------------------------------------------------------------------------------------
# build


def build(family, corner, temperature, out, processes, workdir, force=False, only=None, quick=False, tag="", report=print):
    spec = FAMILIES[family]
    name = f"sg13g2_{family}_{corner}_{label(temperature)}{'_' + tag if tag else ''}.npz"
    path = os.path.join(out, name)
    if os.path.exists(path) and not force:
        report(f"skip {name} (exists)")
        return path
    lib = (os.path.join(MODELS, spec["corners"][corner][0]), spec["corners"][corner][1])
    started = time.time()
    tables = []
    for device in spec["devices"]():
        if only and device.key not in only:
            continue
        report(f"{name}: {device.key} ...")
        tables.append(solve_device(device.thin() if quick else device, lib, temperature, spec["options"], processes, workdir, report))
    if only and not quick and os.path.exists(path):
        # refresh the named devices of a file that exists (with --force) and keep its other tables
        rebuilt = {table.name for table in tables}
        tables = [table for table in load_tables(path).tables.values() if table.name not in rebuilt] + tables
    meta = {
        "pdk": "ihp-sg13g2", "family": family, "title": spec["title"], "corner": corner, "temperature": temperature,
        "library": f"{spec['corners'][corner][0]} {spec['corners'][corner][1]}", "generator": "ihp_sg13g2_devices.py",
    }
    os.makedirs(out, exist_ok=True)
    temporary = path + ".part"
    save_tables(temporary, tables, meta)
    os.replace(temporary, path)
    report(f"wrote {name} in {time.time() - started:.0f} s")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--families", nargs="*", default=list(FAMILIES), choices=list(FAMILIES))
    parser.add_argument("--pairs", nargs="*", help="corner:temperature pairs instead of every combination")
    parser.add_argument("--devices", nargs="*", help="only these devices (table keys)")
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", default=os.path.expanduser("~/work/gmid_luts_devices"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--quick", action="store_true", help="thinned grids, for a test")
    parser.add_argument("--tag", default="", help="suffix of the file names")
    parser.add_argument("--workdir")
    arguments = parser.parse_args()
    workdir = arguments.workdir or tempfile.mkdtemp(prefix="devices_")
    os.makedirs(workdir, exist_ok=True)
    try:
        for family in arguments.families:
            corners = list(FAMILIES[family]["corners"])
            pairs = [(c, t) for c in corners for t in TEMPERATURES]
            if arguments.pairs:
                pairs = [(p.split(":")[0], int(p.split(":")[1])) for p in arguments.pairs if p.split(":")[0] in corners]
            for corner, temperature in pairs:
                build(family, corner, temperature, arguments.out, arguments.processes, workdir, arguments.force, arguments.devices, arguments.quick, arguments.tag)
    finally:
        if not arguments.workdir:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
