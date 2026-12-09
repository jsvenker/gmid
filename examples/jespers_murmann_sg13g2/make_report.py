"""Joins the examples' sections (out/ex*.md) into out/report.md, out/report.html and out/report.pdf.

    ./kit python3 make_report.py

The HTML holds its figures and style (pandoc); the PDF is that HTML printed by a headless
Chromium (Playwright, which setup_toolchain.sh installs; without it there is no PDF).
Examples without a section are listed at the end of the report.
"""

import glob
import json
import os
import re
import subprocess
import sys

from bookkit.report import OUT

# the book's design examples (Chapters 2 to 6) and their chapters
CHAPTERS = {
    "2": "Basic transistor modeling",
    "3": "Basic sizing using the gm/ID methodology",
    "4": "Noise, distortion and mismatch",
    "5": "Practical circuit examples I",
    "6": "Practical circuit examples II",
}
EXAMPLES = {
    "2": [1, 2, 3],
    "3": list(range(1, 14)),
    "4": list(range(1, 9)),
    "5": list(range(1, 12)),
    "6": list(range(1, 10)),
}

CSS = """
body { font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif; max-width: 960px; margin: 2em auto; padding: 0 1em; line-height: 1.45; color: #1a1a1a; font-size: 14px; }
h1 { font-size: 1.9em; border-bottom: 3px solid #1f4e79; padding-bottom: .2em; }
h2 { font-size: 1.5em; margin-top: 2.2em; border-bottom: 1px solid #1f4e79; color: #1f4e79; }
h3 { font-size: 1.25em; margin-top: 2em; color: #1f4e79; }
h4 { font-size: 1.05em; margin-top: 1.4em; }
table { border-collapse: collapse; margin: .8em 0; font-size: 12.5px; }
th, td { border: 1px solid #b8c4d0; padding: 3px 8px; }
th { background: #e6edf4; }
tr:nth-child(even) td { background: #f7f9fb; }
img { max-width: 100%; }
code, pre { font-family: "Cascadia Mono", "DejaVu Sans Mono", monospace; font-size: 12px; background: #f3f3f3; }
pre { padding: .6em; overflow-x: auto; }
em { color: #333; }
@media print { h3 { page-break-before: always; } body { max-width: none; font-size: 11.5px; } table { font-size: 10.5px; } img { max-height: 21cm; } }
"""


def key(chapter, number):
    return f"ex{chapter}_{number:02d}"


def load(chapter, number):
    path = os.path.join(OUT, f"{key(chapter, number)}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def main():
    sections, missing, rows = [], [], []
    for chapter, numbers in EXAMPLES.items():
        body = []
        for number in numbers:
            info = load(chapter, number)
            md = os.path.join(OUT, f"{key(chapter, number)}.md")
            if info is None or not os.path.exists(md):
                missing.append(f"{chapter}.{number}")
                continue
            with open(md, encoding="utf-8") as file:
                body.append(file.read())
            summary = info.get("summary") or {}
            agreement = info.get("max_difference_percent")
            rows.append(
                f"| {chapter}.{number} | {info['title']} | {summary.get('application', '')} | "
                f"{', '.join(f'`{d}`' for d in summary.get('devices', []))} | {summary.get('headline', '')} | "
                f"{'n/a' if agreement is None else f'{agreement:.1f} %'} |"
            )
        if body:
            sections.append(f"## Chapter {chapter}: {CHAPTERS[chapter]}\n\n" + "\n".join(body))

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_intro.md"), encoding="utf-8") as file:
        intro = file.read()
    summary_table = (
        "## Summary\n\n| Example | Title | Application | Device(s) | Result | Worst lookup-vs-ngspice difference |\n"
        "| --- | --- | --- | --- | --- | ---: |\n" + "\n".join(rows) + "\n"
    )
    tail = "" if not missing else "\n## Examples not in this report\n\n" + ", ".join(missing) + "\n"
    text = intro.rstrip() + "\n\n" + summary_table + "\n" + "\n".join(sections) + tail
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as file:
        file.write(text)
    with open(os.path.join(OUT, "report.css"), "w", encoding="utf-8") as file:
        file.write(CSS)
    subprocess.run(
        ["pandoc", "report.md", "-f", "gfm", "-t", "html5", "-s", "--embed-resources", "--css", "report.css",
         "--metadata", "title=The design examples of Jespers and Murmann on IHP SG13G2", "-o", "report.html"],
        cwd=OUT, check=True,
    )
    printed = print_pdf(os.path.join(OUT, "report.html"), os.path.join(OUT, "report.pdf"))
    done = sum(len(v) for v in EXAMPLES.values()) - len(missing)
    print(f"out/report.md, out/report.html{', out/report.pdf' if printed else ''}: "
          f"{done} of {sum(len(v) for v in EXAMPLES.values())} examples"
          + (f"; missing {', '.join(missing)}" if missing else ""))
    return 0


def print_pdf(html, pdf):
    """Prints the HTML to A4 pages with a headless Chromium; False when Playwright is missing."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.goto("file://" + os.path.abspath(html))
        page.pdf(path=pdf, format="A4", print_background=True,
                 margin={"top": "15mm", "bottom": "15mm", "left": "12mm", "right": "12mm"})
        browser.close()
    return True


if __name__ == "__main__":
    sys.exit(main())
