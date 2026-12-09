"""ngspice runs for the examples: one deck in, its printed values and raw vectors out.

    deck = [
        "* intrinsic gain stage",
        *tech.libs(nch),
        nch.instance("M1", "out", "in", "0", "0", W=W, L=L),
        ...,
        ".control",
        "op",
        *spice.operating_point("M1", nch),          # m1_id, m1_gm, m1_gds, ... as printed values
        "ac dec 50 1e3 100e9",
        "meas ac gain_db max vdb(out)",
        "write ex3_01_ac.raw v(out)",
        ".endc",
        ".end",
    ]
    result = spice.run("ex3_01", deck)
    result["m1_gm"], result["gain_db"], result.raw("ex3_01_ac.raw")["v(out)"]

Decks carry their analyses in a .control block. Each runs in out/sim, where its netlist
(<name>.cir), log (<name>.log) and raw files stay for inspection.
"""

from __future__ import annotations

import os
import re
import subprocess

import numpy as np

from mosplot.lookup_table_generator.simulators.spice_simulators.parsers.ngspice import parse_file

from .report import OUT

SIM = os.path.join(OUT, "sim")

_VALUE = re.compile(r"^\s*([A-Za-z_@][^\s=]*)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?=\s|$|,)")
# PSP's operating-point outputs behind the names the tables use; capacitances are totals, as in
# the tables (intrinsic plus overlap, the drain's and the source's with their junction)
_OPERATING_POINT = {
    "id": "abs({p}[ids])", "vgs": "abs({p}[vgs])", "vds": "abs({p}[vds])", "vsb": "abs({p}[vsb])",
    "vth": "abs({p}[vth])", "vdsat": "abs({p}[vdss])",
    "gm": "{p}[gm]", "gmb": "{p}[gmb]", "gds": "{p}[gds]",
    "cgg": "{p}[cgg] + {p}[cgsol] + {p}[cgdol]", "cgs": "{p}[cgs] + {p}[cgsol]", "cgd": "{p}[cgd] + {p}[cgdol]",
    "cdd": "{p}[cdd] + {p}[cgdol] + {p}[cjd]", "css": "{p}[css] + {p}[cgsol] + {p}[cjs]",
    "sth": "{p}[sid]", "sfl": "{p}[sfl]",
}


class SimulationError(RuntimeError):
    pass


class Result:
    """What a run left: `result["name"]` is a value it printed (print, meas, echo "name = value"),
    `result.values` all of them, `result.raw(file)` the vectors of a raw file it wrote, `result.log`
    its log."""

    def __init__(self, name, log):
        self.name = name
        self.log = log
        self.values = {}
        for line in log.splitlines():
            match = _VALUE.match(line)
            if match:
                self.values[match.group(1).lower()] = float(match.group(2))

    def __getitem__(self, key):
        try:
            return self.values[key.lower()]
        except KeyError:
            raise KeyError(f"{self.name} printed no {key}; it printed {sorted(self.values)}") from None

    def __contains__(self, key):
        return key.lower() in self.values

    def raw(self, file, plot=0):
        """Vectors of a raw file the deck wrote, by name ("v(out)", "frequency", "v-sweep");
        `plot` picks one when the file holds several plots. AC vectors are complex."""
        plots, _ = parse_file(os.path.join(SIM, file))
        data = plots[plot]
        return {name: np.array(data[name]) for name in data.dtype.names}


def operating_point(name, mos, parameters=None):
    """Control-block lines that print transistor X<name>'s operating point as <name>_id,
    <name>_gm, <name>_cgg, ... (lower case): the tables' parameters, in magnitudes, capacitances
    as totals. After an `op`, or inside a loop that runs one."""
    probe = "@" + mos.probe(name)
    lines = []
    for key in parameters or _OPERATING_POINT:
        lines.append(f"let {name.lower()}_{key} = {_OPERATING_POINT[key].format(p=probe)}")
        lines.append(f"print {name.lower()}_{key}")
    return lines


def run(name, deck, *, timeout=900, check=True):
    """Runs a deck (a string or a list of lines) in ngspice's batch mode and returns its Result.

    Raises SimulationError when ngspice fails or its log reports an error (check=False returns
    the Result regardless).
    """
    text = deck if isinstance(deck, str) else "\n".join(deck)
    if not re.search(r"^\s*\.control\b", text, flags=re.M | re.I):
        raise ValueError("the deck has no .control block: put its analyses in one")
    # One thread: ngspice's own start-up file sets 8 spinning OpenMP threads, which gain nothing
    # here and stall other runs on the machine
    text = re.sub(r"^(\s*\.control\b.*)$", r"\1\nset num_threads=1", text, count=1, flags=re.M | re.I)
    if not text.endswith("\n"):
        text += "\n"
    os.makedirs(SIM, exist_ok=True)
    with open(os.path.join(SIM, f"{name}.cir"), "w") as file:
        file.write(text)
    log_path = os.path.join(SIM, f"{name}.log")
    if os.path.exists(log_path):
        os.remove(log_path)
    try:
        process = subprocess.run(
            ["ngspice", "-b", "-o", f"{name}.log", f"{name}.cir"],
            cwd=SIM, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise SimulationError(f"{name}: ngspice still ran after {timeout} s") from None
    log = open(log_path).read() if os.path.exists(log_path) else ""
    log += process.stdout or ""
    errors = [line for line in log.splitlines() if re.match(r"\s*(error\b|fatal)", line, flags=re.I)
              or "simulation(s) aborted" in line or "Timestep too small" in line]
    if check and (process.returncode != 0 or errors):
        shown = "\n".join(errors[:12]) or log[-2000:]
        raise SimulationError(f"{name}: ngspice failed (exit {process.returncode}), see out/sim/{name}.log\n{shown}")
    return Result(name, log)
