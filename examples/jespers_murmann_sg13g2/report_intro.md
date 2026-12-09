# The design examples of Jespers and Murmann on IHP SG13G2

Every design example of P. Jespers and B. Murmann, *Systematic Design of Analog CMOS Circuits:
Using Pre-Computed Lookup Tables* (Cambridge University Press, 2017), worked again for IHP's
open 130 nm SiGe BiCMOS process SG13G2: sized from lookup tables of the PDK's own MOS models
(PSP 103.6 in ngspice), in the device that suits the application best, and checked in ngspice.
The book's numbers are for a 65 nm CMOS process; IHP's MOS transistors are slower (the shortest
LV channel is 0.13 µm) and have a larger threshold voltage spread of their own, so specifications that
do not fit are scaled and the scaling is said where it is done.

## Method

Each section follows the book's design flow: the requirement, the choice of device, channel
length and inversion level (gm/ID) from the lookup tables, the de-normalization to currents
and widths, and a check in ngspice with the PDK's models. "Lookup tables" in a comparison
table is what the sizing predicts, "ngspice" what the simulator reports for the sized circuit.

**Devices.** IHP SG13G2 has two MOS families, each with an n- and a p-channel device:

| Device | Supply | Shortest L | Use |
| --- | --- | --- | --- |
| `sg13_lv_nmos`, `sg13_lv_pmos` | 1.2 V (to 1.5 V) | 0.13 µm | core analog, fast |
| `sg13_hv_nmos`, `sg13_hv_pmos` | 3.3 V (to 3.6 V) | 0.45 µm (p: 0.40 µm) | I/O, high swing, high gain per stage |
| `sg13_lv_rf_*`, `sg13_hv_rf_*` | as above | as above | the same models with `rfmode=1`: gate and substrate resistances and a different gate-capacitance model, for RF layouts |

Each example compares the candidates that its specification allows with the figure of merit
that decides its application (supply and headroom first, then speed, noise, current, area,
matching) and uses the best one. The RF variants are candidates for circuits whose bandwidth
reaches about a tenth of the transit frequency (the LNA, the charge amplifier); elsewhere the
standard device is the model of the layout one would draw. The bipolar transistors of the
process are outside the book's method and not considered.

**Lookup tables.** Generated with this fork of Mosplot
(`examples/lookup_table_generator/ihp_sg13g2`): four-dimensional DC sweeps of L, VSB, VGS and
VDS in ngspice, with the operating-point parameters including the thermal and flicker noise
densities. The reference device is 40 µm wide in 20 fingers of 2 µm (the book's Appendix 3
uses 10 µm in 5 fingers); sized transistors get an even number of fingers of about 2 µm. The
standard devices are tabulated at corners tt, ss, ff, sf and fs for -40, 27 and 125 °C, the RF
devices at tt/27 °C, ss/125 °C and ff/-40 °C. Between grid points the tables are interpolated
over log L and linearly in the other variables, and a lookup by gm/ID or ID/W is made at the
grid points around the bias point and interpolated then; against ngspice that is within 1 % for
lengths on and between the grid.

**Conventions.** SI units; voltages are magnitudes (VGS, VDS and VSB are positive for p-channel
devices too); capacitances are totals including overlap and junction parts; `VDS` of a lookup
that gives none is half the supply of the device's family; temperature 27 °C and corner tt unless
an example says otherwise.
