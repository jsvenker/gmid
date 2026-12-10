"""What an example leaves behind: a section of the report, its figures and its numbers.

    rep = Report("3.1", "A basic sizing example", pages="112-116")
    rep.heading("Device")
    rep.text("...")
    rep.table(["Device", "W (um)"], [["sg13_lv_nmos", 74.8]])
    rep.compare([("gm (mS)", 6.283, 6.279), ("|Av0|", 16.3, 16.1)])     # lookup against ngspice
    fig, ax = figure()
    rep.figure(fig, "response", "Magnitude response from ngspice.")
    rep.value("W", W, "m")
    rep.save()

writes out/ex3_01.md, out/ex3_01.json and out/fig/ex3_01_response.png. `make_report.py`
joins the sections. Numbers go in through the script, never by hand.
"""

from __future__ import annotations

import json
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 140, "font.size": 9, "axes.grid": True, "grid.alpha": 0.35,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4, "legend.fontsize": 8,
    "figure.constrained_layout.use": True,
})

_PREFIXES = {-18: "a", -15: "f", -12: "p", -9: "n", -6: "µ", -3: "m", 0: "", 3: "k", 6: "M", 9: "G", 12: "T"}


def eng(value, unit="", digits=3):
    """A number with its SI prefix: eng(4.19e-4, "A") is "419 µA"."""
    if value is None or not math.isfinite(value):
        return "n/a"
    if value == 0:
        return f"0 {unit}".strip()
    exponent = max(-18, min(12, 3 * math.floor(math.log10(abs(value)) / 3)))
    mantissa = value / 10 ** exponent
    return f"{mantissa:.{digits}g} {_PREFIXES[exponent]}{unit}".strip()


def figure(rows=1, columns=1, size=(6.4, 3.8), **kwargs):
    """A matplotlib figure and its axes in the report's style."""
    return plt.subplots(rows, columns, figsize=size, **kwargs)


def escape(text):
    """A pipe inside a table cell ends it: |Av0| is written \\|Av0\\|."""
    return re.sub(r"(?<!\\)\|", r"\\|", text)


def _cell(value, digits):
    if isinstance(value, str):
        return escape(value)
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}g}"


class Report:
    """One example's section. `example` is its number in the book ("3.1"; "5.2a" and the like
    for a design walk-through the book does not number), `pages` those of the Zotero copy."""

    def __init__(self, example, title, pages=""):
        self.example = example
        self.title = title
        self.pages = pages
        chapter, _, number = example.partition(".")
        digits = "".join(c for c in number if c.isdigit())
        self.key = f"ex{chapter}_{int(digits):02d}{number[len(digits):]}" if digits else f"ex{chapter}_{number}"
        self._lines = []
        self._values = {}
        self._figures = []
        self._differences = []
        self._chosen = []
        self._summary = None
        self._uncounted = []

    def heading(self, text):
        self._lines += [f"#### {text}", ""]

    def text(self, markdown):
        """Paragraphs of Markdown, separated by blank lines; line breaks inside one do not count."""
        for paragraph in markdown.strip().split("\n\n"):
            self._lines += [" ".join(paragraph.split()), ""]

    def bullets(self, items):
        self._lines += [f"- {' '.join(item.split())}" for item in items] + [""]

    def table(self, headers, rows, caption="", digits=4, align=None):
        """A table; numbers are shown with `digits` significant digits, strings as they are.
        `align` gives each column "l", "r" or "c" (default: the first left, the others right)."""
        if caption:
            self._lines += [f"*{caption}*", ""]
        align = align or "l" + "r" * (len(headers) - 1)
        rules = {"l": " --- ", "r": " ---: ", "c": " :---: "}
        self._lines.append("| " + " | ".join(escape(header) for header in headers) + " |")
        self._lines.append("|" + "|".join(rules[a] for a in align) + "|")
        for row in rows:
            self._lines.append("| " + " | ".join(_cell(value, digits) for value in row) + " |")
        self._lines.append("")

    def candidates(self, rows, chosen, caption="", digits=4):
        """The device choice: `rows` maps each candidate device to a dict of the numbers its
        choice rests on (the keys are the columns), plus an optional "verdict" text; `chosen` is
        the device or devices picked (marked in the last column). The first candidate must have
        every column. A section with several choices (one per role or option) calls it once per
        choice; the summary lists every device chosen."""
        chosen = [chosen] if isinstance(chosen, str) else list(chosen)
        columns = [key for key in next(iter(rows.values())) if key != "verdict"]
        table = []
        for name, metrics in rows.items():
            mark = "**chosen**" if name in chosen else ""
            verdict = metrics.get("verdict", "")
            table.append([name] + [metrics.get(key, "n/a") for key in columns] + [" ".join(part for part in (mark, verdict) if part)])
        self.table(["Device"] + columns + ["Verdict"], table, caption, digits, align="l" + "r" * len(columns) + "l")
        self._chosen += [name for name in chosen if name not in self._chosen]

    def compare(self, rows, caption="", labels=("Lookup tables", "ngspice"), digits=4, counted=True):
        """A table of (quantity, expected, simulated) rows with their difference in percent; the
        largest difference of the counted tables is the example's agreement (see `summary`), and
        one above 10 % is reported when the section is saved. `counted=False` shows the rows with
        their differences but leaves them out of the agreement: see `book_formula` and `circuits`."""
        table = []
        for quantity, expected, simulated in rows:
            if expected in (None, 0) or simulated is None or not (math.isfinite(expected) and math.isfinite(simulated)):
                difference = "n/a"
            else:
                percent = 100 * (simulated / expected - 1)
                (self._differences if counted else self._uncounted).append((abs(percent), quantity))
                difference = f"{percent:+.1f} %"
            table.append([quantity, expected, simulated, difference])
        self.table(["Quantity", labels[0], labels[1], "Difference"], table, caption, digits)

    def book_formula(self, rows, caption="", labels=("Book's formula", "ngspice"), digits=4):
        """The closed-form expressions the book prints, against ngspice: shown with their differences, not
        counted in the example's agreement. The agreement is that of the lookups' own prediction
        (`compare`), which carries what such a formula neglects (output conductances, drain and
        gate-drain capacitances, ...); a formula's error is the formula's, and the section says why."""
        self.compare(rows, caption, labels, digits, counted=False)

    def circuits(self, rows, caption="", labels=("Ideal sources", "Transistors"), digits=4):
        """Two ngspice circuits against each other (an idealization and the circuit with transistors
        in its place): not a prediction, so not counted in the example's agreement."""
        self.compare(rows, caption, labels, digits, counted=False)

    def summary(self, application, headline, devices=None):
        """What the summary table of the whole report shows for this example: the application in
        a few words, the headline result (sizes and the main figures), and the device or devices
        used (default: those of `candidates`)."""
        self._summary = {"application": application, "headline": headline,
                         "devices": [devices] if isinstance(devices, str) else list(devices or self._chosen)}

    def code(self, text, language=""):
        self._lines += [f"```{language}", text.rstrip(), "```", ""]

    def figure(self, fig, name, caption):
        """Saves a matplotlib figure as out/fig/<example>_<name>.png and places it here."""
        os.makedirs(os.path.join(OUT, "fig"), exist_ok=True)
        file = f"{self.key}_{name}.png"
        fig.savefig(os.path.join(OUT, "fig", file))
        plt.close(fig)
        self._figures.append(file)
        self._lines += [f"![{caption}](fig/{file})", "", f"*Figure {self.example}-{len(self._figures)}: {caption}*", ""]

    def value(self, key, value, unit=""):
        """A result for out/<example>.json: what later examples and the summary read."""
        if hasattr(value, "tolist"):
            value = value.tolist()
        self._values[key] = {"value": value, "unit": unit}

    def save(self):
        os.makedirs(OUT, exist_ok=True)
        pages = f" (book p. {self.pages})" if self.pages else ""
        head = [f"### Example {self.example}: {self.title}{pages}", ""]
        with open(os.path.join(OUT, f"{self.key}.md"), "w", encoding="utf-8") as file:
            file.write("\n".join(head + self._lines).rstrip() + "\n")
        with open(os.path.join(OUT, f"{self.key}.json"), "w", encoding="utf-8") as file:
            json.dump({"example": self.example, "title": self.title, "pages": self.pages, "summary": self._summary,
                       "chosen": self._chosen,
                       "max_difference_percent": max((d for d, _ in self._differences), default=None),
                       "uncounted_difference_percent": max((d for d, _ in self._uncounted), default=None),
                       "figures": self._figures, "values": self._values}, file, indent=1, ensure_ascii=False)
        print(f"wrote out/{self.key}.md, {len(self._figures)} figure(s), {len(self._values)} value(s)")
        for percent, quantity in sorted(self._differences, reverse=True):
            if percent > 10:
                print(f"WARNING: {self.key}: {quantity!r} differs from ngspice by {percent:.1f} % (> 10 %)")


def load(example):
    """The values another example saved: load("3.3")["W"] is {"value": ..., "unit": ...}."""
    key = Report(example, "").key
    with open(os.path.join(OUT, f"{key}.json"), encoding="utf-8") as file:
        return json.load(file)["values"]
