# Tables of the other devices of IHP SG13G2

`docs/lookup_tables.md` describes the tables of the MOS transistors. The PDK has other devices that a design uses
and whose behaviour a table should answer: the SiGe bipolar transistors, MOS capacitors, the varactor, the ESD clamps
and the diodes. They have other axes (VBE and VCE, the voltage across a capacitor, an emitter length) and other
quantities (currents, admittances, noise), so they have tables of their own, in files of their own:

| file | devices (table names) | corners |
|---|---|---|
| `sg13g2_hbt_<corner>_<T>.npz` | `npn13G2`, `npn13G2l`, `npn13G2v`, `pnpMPA` and, for each, `<name>_noise` | typ, bcs, wcs |
| `sg13g2_moscap_tt_<T>.npz` | `sg13_moscap_n`, `sg13_moscap_p` | tt (the PDK has no other) |
| `sg13g2_varactor_<corner>_<T>.npz` | `sg13_hv_svaricap` | tt, ss, ff, sf, fs |
| `sg13g2_esd_clamp_<corner>_<T>.npz` | `nmoscl_2`, `nmoscl_4` | tt, ss, ff, sf, fs |
| `sg13g2_diode_<corner>_<T>.npz` | `dantenna`, `dpantenna`, `schottky_nbl1`, `diodevdd_2kv`, `diodevdd_4kv`, `diodevss_2kv`, `diodevss_4kv`, `dpwdnw`, `ddnwpsub` | tt, ss, ff |

`<T>` is `minus40C`, `27C` or `125C`: 51 files, about 430 MB. The 5-terminal HBTs (`npn13G2_5t`, `npn13G2l_5t`, `npn13G2v_5t`)
are the same transistor with the thermal node on a pin; with that pin floating, as it is when only the electrical
behaviour is wanted, ngspice's DC solution is identical to the 4-terminal one to the last printed digit (checked at
four biases up to 25 mW, Nx = 2). `dpwdnw` and `ddnwpsub` are the two diodes of the `isolbox` (isolated p-well to deep n-well,
and deep n-well to substrate), which the model keeps apart: one table for each. The corners are those of the PDK's own
libraries (`cornerHBT.lib`, `cornerMOSCAP.lib`, `cornerMOShv.lib`, `cornerMOSlv.lib`, `cornerDIO.lib`); the diode
corners change the Schottky diode only (its saturation current and flicker coefficient), so the other diodes are the
same in all three. `ihp_sg13g2_devices_describe.py` lists every table of a folder with its axes, quantities and units.

## Reading them

```python
from mosplot.lookup import load_tables

hbt = load_tables("sg13g2_hbt_typ_27C.npz")["npn13G2"]       # axes: nx, vbe, vce
vbe = hbt.solve("vbe", "ic", 1e-3, nx=2, vce=1.0)             # the VBE that gives 1 mA in two emitters at 1 V
hbt.lookup("gm", nx=2, vbe=vbe, vce=1.0) / 1e-3               # gm / IC, 1/V
hbt.lookup("ft", nx=2, vbe=vbe, vce=1.0)                      # Hz

noise = load_tables("sg13g2_hbt_typ_27C.npz")["npn13G2_noise"]
noise.noise_parameters(nx=2, vbe=vbe, vce=1.0, f=5e9)         # nfmin (dB), rn, zopt, nf50
noise.noise_figure(30 + 20j, nx=2, vbe=vbe, vce=1.0, f=5e9)   # dB, any source impedance
```

* A table is a regular grid: `table.axes` (name to increasing array), `table.quantities`, `table.units`,
  `table.descriptions`. `lookup(quantity, **one value per axis)` interpolates linearly along every axis (the values may
  be arrays); `solve(axis, quantity, value, **the other axes)` returns the axis value where the quantity has the value;
  `ratio`, `complex_quantity` (`y_g_g_1G` is `y_g_g_1G_re + j y_g_g_1G_im`).
* Currents, conductances, noise densities and other quantities that span decades are interpolated along the bias
  axes in a signed logarithmic scale (`table.scales`): an exponential I(V) on a 10 mV grid is interpolated within a
  fraction of a percent, where a linear interpolation is 2 % off. Along the axes that scale the device
  (`table.size_axes`: widths and lengths, emitter count and length, finger counts) a quantity is interpolated
  linearly in its own value, because an area or a perimeter is linear in them: in the logarithm the middle of 5 to
  10 um comes out 5.7 % low, which cost the MOS capacitors and the diodes several percent at their worst points (Checks). The noise
  tables have no size axes: their sizes are discrete devices, and Sen falls with the size where Sin rises.
* A value outside the grid raises `ValueError` (`extrapolate="clip"` holds it at the edge). A point whose simulation
  failed is NaN, and so is every lookup that interpolates to it. The generator reports such points; the files built
  have them only where the model has no operating point (npn13G2 and npn13G2l at VBE above 0.8 V and VCE of 2 V and
  more, where the self-heating runs away: all outside `valid`, none in the typical 27 C and worst-case-speed 125 C files,
  up to 1.1 % of a table's points in the best-case-speed 125 C one) and the quantities that are undefined by their
  nature: fT and fmax where |h21| or Mason's U never crosses 1 between 1 MHz and 1 THz, the quality factor where the
  conductance is not positive, and the noise parameters where the fit is not physical.
* Currents are those flowing into the terminal; the pnpMPA's are magnitudes, with VEB and VEC positive. Voltages are
  those of the terminals, the other terminals of a diode, capacitor or clamp at 0 V (the axes say which differences).
  Admittances `y_<row>_<column>_<f>` are the current into the row's terminal per volt at the column's, every other
  terminal AC grounded, at 1 MHz (`1M`), 1 GHz (`1G`) and 10 GHz (`10G`); `c_<f>` is Im(Y)/omega of the main terminal
  and `q_<f>` Im(Y)/Re(Y).
* Geometry axes that are not continuous in the layout (emitter count `nx`, finger count, the varactor's two lengths
  and two widths) take their grid values; between them the table interpolates linearly, which is exact for an
  additive quantity and a guess otherwise.

## How the points are made

Each point is one ngspice operating point followed by small-signal analyses, in loops of one ngspice process per
chunk of at most 350 points (`ihp_sg13g2_devices.py`), so a quantity is what the device's terminals show, parasitic
resistances and capacitances of the model included, not only the operating-point variables of its core. Every point
echoes the bias it ran at, and the generator rejects a point that ran at another one than its grid's (ngspice's
`compose` command silently drops everything after a negative value, which an early version of the generator suffered).
A point whose operating point fails (ngspice has echoed its bias and no current; one that fails inside a long loop often
converges alone) is retried in chunks of 20, then one by one, then one by one with looser solver options (`gmin` 1e-16,
`reltol` 1e-3, more iterations: they rescued 11 of 16 and 24 of 28 points of the typical 125 C file); what still fails is
NaN, and the generator reports it.

ngspice's default `gmin` of 1e-12 S puts 1 pA at 1 V into every leakage, so the bipolar transistors and diodes run with
`gmin = abstol = 1e-18` and `reltol = 1e-4`, the MOS capacitors with `gmin = abstol = 1e-15` and ngspice's `reltol`
(1e-3), and the varactor and clamps with ngspice's defaults: the PSP operating points stall below `gmin` 1e-15 at 125 C
and at `reltol` 1e-4 at -40 C. A current below about 1 pA is therefore not resolved in the varactor and clamps tables.

## Bipolar transistors

`npn13G2` (Nx = 1..10 emitters of 0.07 x 0.9 um), `npn13G2l` (Nx = 1..4, emitter 0.07 um x El, El = 1..2.5 um),
`npn13G2v` (Nx = 1..4, 0.12 um x El, El = 1..5 um; BVCEO 2.5 V) are VBIC level 9 models with self-heating, as in the
PDK's 4-terminal subcircuits (collector, base, emitter, substrate); `pnpMPA` is a vertical Gummel-Poon PNP, one layout.
The grids: VBE 0.45 to 1.00 V (0.90 V for the V transistor) in 10 mV steps, VCE 0 to 2.5 V (50 mV steps to 0.6 V, 100 mV
to 2.0 V), the emitter lengths in steps of 0.25 um (L) and 0.5 um (V). `valid` is 1 where VBE and VCE are within the
range the model card documents (0.65..0.96 V and 0.4..2.0 V for the G2 and L; 0.65..0.84 V and 0.8..2.3 V for the V)
and, for npn13G2, IC below 3 mA per emitter; outside it the model still converges but is not characterised.

Quantities (units in the table): the terminal currents `ic`, `ib`, the internal junction voltages `vbei`, `vbci`, the
device temperature and power `tj`, `power` (self-heating is on, so a point at a milliwatt is hotter than the
ambient), the model's small-signal values `gm`, `gpi`, `gmu`, `go` (output conductance, positive, isothermal; the DC
slope of `ic` along `vce` adds self-heating), `gx` (conductance of the intrinsic base resistance; the extrinsic one
is a constant of the model card), `cbe`, `cbc`, then what the terminals show at 100 MHz (`y11` ... `y32`, collector and
emitter or base and emitter AC grounded) and the capacitances made of it (`cin`, `cpi_x`, `cmu_x`, `cout`), the
transition frequency `ft` (|h21| = 1 with the collector AC shorted) and `fmax` (Mason's unilateral gain U = 1), both
measured on the model by ngspice between 1 MHz and 1 THz, and the shot-noise densities `sic`, `sib` (2 q I).

### Noise tables (`<device>_noise`)

A transistor's noise is given as the four numbers of the chain representation, as functions of geometry, bias and
frequency (1 Hz to 100 GHz, five points per decade): the equivalent input noise voltage density `sen` (V^2/Hz, in series
with the base) and current density `sin` (A^2/Hz, in parallel with it) and the real and imaginary parts `cr`, `ci` of
their correlation. With the source impedance Zs = R + jX the noise referred to the source's EMF is

    Sv = Sen + |Zs|^2 Sin + 2 (R Cr + X Ci) + 4 k T R

so that the noise figure for any source follows (`noise_figure`), and so do the minimum noise figure, the noise
resistance and the optimum impedance (`noise_parameters`, at T0 = 290 K: `ropt = sqrt(Sen Sin - Ci^2) / Sin`,
`xopt = -Ci / Sin`, `Fmin = 1 + (Ropt Sin + Cr) / (2 k T0)`, `Rn = Sen / (4 k T0)`). They are exact for the model: ngspice's
noise analysis gives Sv for any source impedance, and the four numbers are a weighted least-squares fit (relative error of
Sv) of eight runs, six with a real source resistance from 0.01 ohm to 5 V / IB and two with an inductor in series,
which a transistor with a collector held at its DC voltage needs because Cr is a millionth of Sen at low current and only
a source near the optimum impedance shows it. An independent check agrees with the prediction of the four numbers to
0.002 dB (Checks). Below 100 MHz `ci` is taken as 0
(the inductor run starts there). The noise grid is coarser than the main one (VBE 0.5 to 1 V in 20 mV steps, VCE 0.6, 1,
1.5, 2 V, every second emitter length); NaN marks a point where the fit violates |C|^2 <= Sen Sin by more than 5 %,
which happens only at the lowest currents. The base current flicker noise of the model card (KFN, AFN, BFN) is in `sin`
at low frequency: for one emitter of the npn13G2 at 0.8 uA of base current the 1/f term meets the shot noise 2 q IB near 1 MHz (computed from KFN and AFN).

## MOS capacitors

`sg13_moscap_n` (gate to p-substrate, accumulation for negative V) and `sg13_moscap_p` (gate to n-well): PSP 103.6
with drain, source and bulk tied, W and L 1..30 um (6 values each; the area and edge terms make the quantities bilinear
in W and L, which the linear interpolation along these size axes reproduces), V(G) minus V(well) from -1.5 to +1.5 V in 25 mV steps.
Quantities: the DC currents `i_g`, `i_sub` (gate leakage), the admittance `y_g_g_<f>_re/im`, `c_<f>`, `g_<f>`, `q_<f>`,
and the short-circuit noise current density of the gate `sn_g_<f>`.

## Varactor

`sg13_hv_svaricap` (mosvar OSDI model): two gates G1, G2 over one n-well W, substrate at 0 V; l 0.3 or 0.8 um, w 3.74
or 9.74 um, Nx 1..10 (1, 2, 3, 4, 5, 6, 8, 10); both gates at the DC voltage `vgw` above the well (-3.3 to +3.3 V) and
the well `vw` (0, 1.65, 3.3 V) above the substrate. The two gates are identical, so the table keeps Y(G1,G1), Y(G2,G1),
Y(W,G1), Y(G1,W), Y(G2,W), Y(W,W). `c_diff_<f>`, `g_diff_<f>`, `q_diff_<f>` are those of the gate pair driven
differentially with the well AC grounded (Y = (y11 - y21) / 2), which is how it tunes an oscillator. `sn_g1_<f>`, `sn_w_<f>`
are the noise densities of the terminals.

## ESD clamps

`nmoscl_2`, `nmoscl_4`: a grounded-gate NMOS (PSP, W = 168 um, L = 0.36 um), drain at VDD, gate, source and bulk at VSS;
V = V(VDD) - V(VSS) from -1.5 to 5 V in 50 mV steps. The model has no snapback: it is the transistor's own current, with
impact ionisation, not the clamp's trigger and holding behaviour, so the table describes the clamp's leakage, forward
diode, capacitance and noise, not its protection. Scale with the multiplier m by multiplying currents, admittances and
noise.

## Diodes

* `dantenna` (n+ in p-substrate, anode = substrate) and `dpantenna` (p+ in n-well): l, w 0.48 um to 100 um (12 values),
  V(anode) - V(cathode) from -13 to +1 V, with 20 mV steps over the breakdown wall. The wall (1 mA at l = w = 100 um)
  is at -10.9, -11.7 and -12.8 V at -40, 27 and 125 C for the dantenna, at -11.3 and -12.1 V at the two lower
  temperatures for the dpantenna, which at 125 C reaches 1 nA at -12.8 V and has its wall beyond the table. The model
  is designed for the reverse direction; the bipolar effect in the forward direction is not modelled.
* `dpwdnw` (isolated p-well to deep n-well, down to -9.7 V, where the model's breakdown at `bv` = 9.7 V and `nbv` = 0.1
  turns into an exponential wall: at 125 C the current is 1 nA at -9.1 V and 1 mA at -9.2 V) and `ddnwpsub` (substrate to
  deep n-well, down to -14 V: 1 mA at -13.5 V at 27 C, at -12.5 V at 125 C, not reached at -40 C): l, w 3 to 100 um
  (7 values). The inner area of the model is (w - 2.1 um)(l - 2.1 um), so a smaller size is not a device, and ngspice
  finds no operating point for it at 125 C.
* `schottky_nbl1`: Nx x Ny cells (1..10 each) of 1 um x 0.3 um; V(A) - V(C) from -5 to +1 V and V(C) - V(S) of 0, 1.2, 3.3
  V; the corners scale the saturation current (0.85, 1.28, 1.92) and the flicker coefficient (0.4, 1, 1.61).
* `diodevdd_<2|4>kv` (PAD to VDD, plus the substrate diode VSS to VDD) and `diodevss_<2|4>kv` (VSS to PAD, plus the same
  substrate diode): `vpd` = V(PAD) - V(VDD) or `vpad` = V(PAD) - V(VSS) with the supply `vdd` of 0 to 5 V as the second
  axis.

A diode quantity is the current into the anode terminal and the admittance and noise of it, as for the capacitors.
Deep in breakdown the currents are the model's: limited only by the series resistance, which for the large devices is
amperes.

## Checks

The numbers below were measured on the tables as built before three later changes: linear interpolation along the size
axes (the reader and `size_axes` in the files), 20 mV grids over the diodes' breakdown walls with the isolbox sizes
starting at 3 um, and the retries with looser solver options. The same checks have not been run on the final tables;
`ihp_sg13g2_devices_check.py FILE... --points 60 [--valid]` does it in about 3 minutes for 12 files.

* `ihp_sg13g2_devices_check.py` draws random points between the grid points (60 per table, in the range the model card
  documents for the bipolar transistors), simulates each with the generator's own netlist and compares every quantity
  with the table's lookup. A difference counts relative to the larger of the two values and never below a floor: 10 fA
  for a current, 10 pS for a conductance, a thousandth of the largest value for a quantity that changes sign. Over the 61
  tables of 12 files (the HBTs at typical 27 C, worst-case-speed 125 C and best-case-speed -40 C, every other family at two
  temperatures or corners), taking each table's median difference over its quantities: the bipolar transistors 0.002 to
  0.21 %, their noise tables 0.07 to 1.1 %, the MOS capacitors 0.27 to 0.46 %, the varactor 0.004 to 0.006 %, the clamps
  0.005 to 0.008 %, the diodes 0.0004 to 0.07 % (the two isolbox diodes up to 2.9 %). Taking each table's largest
  difference of each quantity, and the median of those over the quantities: the bipolar tables 0.6 to 2.2 % (5.2 % for
  npn13G2v at worst-case-speed 125 C, 13.6 % for the pnpMPA there, whose collector is the substrate and whose table extends to
  VEC below VEB), their noise tables 2.3 to 8.8 % (52 and 94 % for npn13G2 and npn13G2l at best-case-speed -40 C, where the
  lowest VBE of the documented window carries picoamperes), the MOS capacitors 4.9 to 8.7 %, the varactor 0.33 to 0.35 %, the
  clamps 2.4 to 8.8 %, the diodes 1.4 to 12.5 % (84 % for dpwdnw and 99.7 % for ddnwpsub at 125 C, whose breakdown wall fell
  between two 0.5 V grid points). The single largest difference of a quantity is at a point where something changes sign or
  crosses a decade-wide wall: the base current of a bipolar transistor near VCE = 1.5 V, where avalanche multiplication
  reverses it; a leakage current within 20 mV of zero volts across a junction or a capacitor's gate current where it
  changes sign; the conductance of a diode in breakdown. There a relative difference is meaningless and an absolute one is
  a few femtoamperes. For the noise tables the useful measure is the noise figure, interpolated from the table against the
  simulation: NFmin differs by 0.0004 to 0.016 dB at the median and by 0.05 to 0.9 dB at worst, the noise figure with a
  50 ohm source by 0.003 to 0.08 dB at the median and 0.06 to 0.7 dB at worst.
* The size axes, on the same tables and points: the median over the quantities of their largest difference fell for the
  MOS capacitors from 7.5 and 5.8 % to 2.5 % at 27 C (8.7 and 4.9 % to 4.6 and 1.5 % at -40 C), at 27 C for the dantenna
  from 10.9 to 7.0 %, the ddnwpsub from 5.2 to 0.5 %, the dpantenna from 7.4 to 2.1 % and the dpwdnw from 8.5 to 1.9 %,
  for the npn13G2v from 1.6 to 1.1 % at 27 C and from 1.7 to 0.6 % at -40 C; the median of the medians of the ddnwpsub at
  125 C fell from 2.9 to 0.011 %.
* `ihp_sg13g2_devices_noise_check.py` predicts the noise figure of the three npn transistors at three biases, four
  frequencies from 1 to 40 GHz and five source impedances (50 ohm, 500 ohm, 20 + j30, 100 + j200, 5 + j60 ohm) from the
  four numbers of the typical 27 C table at grid points and compares it with ngspice's own noise analysis of a netlist
  with that source: the largest difference is 0.002 dB, the median 0.00001 dB.
* The isolbox is its two diodes: ngspice's `isolbox` at five biases and the two tables agree to 0.1 % at the four where
  the sizes are on the grid (at 7 x 14 um, between grid sizes, the 1 fA leakage differed by 6 to 11 %, before the size
  axes). The varactor's two gates are identical to the last digit (three biases, all four mutual admittances).

The noise densities of the MOS capacitor and the varactor are ngspice's own: they equal 4 k T Re(Y) (Nyquist) where the loss is
a series resistance (accumulation or strong inversion at 1 GHz, ratio 1.000), and exceed it by up to three decades in
depletion, where PSP's channel noise is that of a transistor at the same bias; a VCO designer should use these, not the
Nyquist value.

## What is not in the tables

* The MIM, MOM and RF MIM capacitors, resistors, inductors, bond pads, taps and the isolbox as one device (it is its two
  diodes) were not asked for.
* The HBT noise stops at 100 GHz and has no temperature axis other than the three files; NFmin is exact for the model
  but the model's own validity (collector current below 3 mA per emitter for the npn13G2, a VBE window of 0.65 to 0.96 V)
  limits what it says about real silicon. Self-heating is in the DC solution and not in the small-signal analysis above a
  few MHz, as in the circuit.
* Intermediate emitter counts between the integer ones, and any geometry outside the model cards' ranges.
* The MOS tables' noise: they hold the PSP thermal drain-current density `sth` and the flicker density `sfl` at 1 Hz,
  not the gate-current shot noise, the induced gate noise and its correlation, nor the gate resistance's noise (the RF
  devices' RSHG, RINT, RBULK, RWELL).
