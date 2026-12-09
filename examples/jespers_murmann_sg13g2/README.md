# The examples of Jespers and Murmann's book on IHP SG13G2

Every design example of P. Jespers and B. Murmann, *Systematic Design of Analog CMOS Circuits:
Using Pre-Computed Lookup Tables* (Cambridge University Press, 2017), worked again for the open
130 nm process IHP SG13G2: sized with this fork's lookup tables, in the device of the PDK that
suits the application best, and checked in ngspice with the PDK's models.

One script per example, `ch<chapter>/ex<chapter>_<number>.py`. A script sizes the circuit by
lookups, simulates it, and writes its section of the report: `out/ex3_01.md`, the figures in
`out/fig`, the key numbers in `out/ex3_01.json`, and its netlists and logs in `out/sim`.
`make_report.py` joins the sections into `out/report.md`, `.html` and `.pdf`.

## Running

The scripts need ngspice with the PDK's models, Python with this clone's mosplot, and the lookup
tables. `setup_toolchain.sh` builds the first two from sources, without a package manager
(ngspice 47 from its release tarball, the PDK's models from a sparse clone of IHP-Open-PDK with
the PSP model compiled to OSDI by OpenVAF-reloaded, Python 3.12 in a virtual environment), and
`kit` runs a command with them, in this folder:

```
./setup_toolchain.sh
./kit python3 ch3/ex3_01.py
./kit python3 make_report.py
```

The tables come from `examples/lookup_table_generator/ihp_sg13g2/ihp_sg13g2_ngspice.py` and
are read from `~/work/gmid_luts`. `GMID_EDA`, `GMID_VENV` and `GMID_LUTS` name other folders
(see `kit`).

## The tables

| File | Devices | Supply | L | VGS, VDS | VSB |
| --- | --- | --- | --- | --- | --- |
| `sg13g2_lv_<corner>_<T>.npz` | `sg13_lv_nmos`, `sg13_lv_pmos` | 1.2 V | 0.13 to 10 µm | 0 to 1.5 V | 0 to 1.2 V |
| `sg13g2_hv_<corner>_<T>.npz` | `sg13_hv_nmos`, `sg13_hv_pmos` | 3.3 V | 0.45 (PMOS 0.4) to 10 µm | 0 to 3.6 V | 0 to 3.3 V |
| `sg13g2_lv_rf_<corner>_<T>.npz` | `sg13_lv_rf_nmos`, `sg13_lv_rf_pmos` | 1.2 V | as LV | as LV | as LV |
| `sg13g2_hv_rf_<corner>_<T>.npz` | `sg13_hv_rf_nmos`, `sg13_hv_rf_pmos` | 3.3 V | as HV | as HV | as HV |

Standard devices: corners tt, ss, ff, sf, fs at -40, 27 and 125 °C. RF devices (the same
models with `rfmode=1`): tt at 27 °C, ss at 125 °C, ff at -40 °C. The reference device is
40 µm wide in 20 fingers of 2 µm; sized transistors get an even number of fingers of about
2 µm (`Mos.fingers`), because these models depend on the finger width and count.

## Writing an example

```python
from bookkit import Report, eng, figure, load, spice, tech

nch = tech.device("sg13_lv_nmos")                    # tt, 27 °C; tech.device(name, "ss", 125)
jd = nch.lookup("ID_W", GM_ID=15, L=0.13e-6)         # VDS defaults to half the supply, VSB to 0
vgs = nch.lookup_vgs(GM_ID=15, L=0.13e-6)
```

- `bookkit.tech`: the devices (`tech.STANDARD`, `tech.RF`), their supplies, shortest lengths,
  mismatch coefficients, `.lib` lines (`tech.libs`) and netlist lines (`Mos.instance`).
- `mosplot.lookup.Device`: the book's `lookup` and `lookupVGS`, in SI units and magnitudes:
  lengths in metres, `ID_W` in A/m, and VGS, VDS, VSB positive for PMOS too. Arrays broadcast:
  two of the same length give values pair by pair (the book's `diag(lookup(...))`), and
  `L=L[:, None], GM_ID=g[None, :]` gives a grid. Besides the book's parameters there are the
  higher derivatives of the drain current (`GM2`, `GM3`, `GDS2`, `X11`, ...).
- `bookkit.spice`: `spice.run(name, deck)` runs a deck and returns the values it printed and the
  raw files it wrote; `spice.operating_point("M1", mos)` prints a transistor's operating point
  under the tables' names.
- `bookkit.Report`: text, tables, lookup-against-ngspice comparisons, figures and values.
  Every number in a section comes from the script.

`ch3/ex3_01.py` is the pattern: what the book asks, the devices compared and the one chosen,
the design, the ngspice check, and what differs from the book.
