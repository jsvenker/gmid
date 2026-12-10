"""Markdown listing of the tables of a folder written by ihp_sg13g2_devices.py: for each device its notes, its axes
with their ranges and every quantity with its unit and meaning, read from the first file of each family.

    python3 ihp_sg13g2_devices_describe.py ~/work/gmid_luts_devices > listing.md
"""

from __future__ import annotations

import argparse
import glob
import os

from mosplot.lookup import load_tables

ORDER = ("hbt", "moscap", "varactor", "esd_clamp", "diode")


def describe(folder):
    lines = []
    for family in ORDER:
        files = sorted(glob.glob(os.path.join(folder, f"sg13g2_{family}_*.npz")))
        if not files:
            continue
        reference = next((f for f in files if f.endswith("_27C.npz")), files[0])
        file = load_tables(reference)
        corners = sorted({os.path.basename(f).split("_")[2 if family != "esd_clamp" else 3] for f in files})
        lines += [f"## {file.meta['title']} (`sg13g2_{family}_<corner>_<T>.npz`, {len(files)} files)", "",
                  f"Corners {', '.join(corners)}; temperatures -40, 27, 125 C. Listing of `{os.path.basename(reference)}`.", ""]
        for name, table in file.items():
            lines += [f"### {name}", "", table.attrs.get("notes", ""), ""]
            lines += ["| axis | unit | points | from | to |", "|---|---|---|---|---|"]
            for axis, values in table.axes.items():
                lines.append(f"| `{axis}` | {table.units.get(axis, '')} | {len(values)} | {values[0]:g} | {values[-1]:g} |")
            lines += ["", "| quantity | unit | meaning |", "|---|---|---|"]
            for quantity in table.quantities:
                lines.append(f"| `{quantity}` | {table.units.get(quantity, '')} | {table.descriptions.get(quantity, '')} |")
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder")
    print(describe(parser.parse_args().folder))


if __name__ == "__main__":
    main()
