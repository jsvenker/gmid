# Lookups in the style of Jespers and Murmann's book

*Systematic Design of Analog CMOS Circuits* (Jespers and Murmann, 2017) reads its lookup tables
through two Matlab functions, `lookup` and `lookupVGS` (Appendix 2). `mosplot.lookup.Device` gives
both on a table of the lookup table generator, so that the book's design flows, its scripts and its
examples carry over line by line.

```python
from mosplot.lookup import Device

nch = Device("sg13g2_lv_tt_27C.npz", "sg13_lv_nmos")    # a table (dict or .npz path) and a device in it

jd  = nch.lookup("ID_W", GM_ID=15, VDS=0.6, L=0.13e-6)   # lookup(nch,'ID_W','GM_ID',15,'VDS',0.6,'L',0.13)
vgs = nch.lookup_vgs(GM_ID=15, VDS=0.6, L=0.13e-6)       # lookupVGS(nch,'GM_ID',15,'VDS',0.6,'L',0.13)
```

Everything is in SI units (lengths and widths in metres, so `ID_W` is in A/m) and in magnitudes:
VGS, VDS and VSB are positive for an n-channel and a p-channel device alike, VSB being the reverse
bias of the bulk. A table made with Mosplot's own sign convention (negative VGS, VDS for PMOS, VBS
axes of either direction) is read the same way.

## `lookup(out, **kwargs)`

`out` is a parameter or a ratio of two, joined by an underscore: `ID`, `GM`, `GDS`, `VT`, `CGG`,
`CDD`, `STH`, `GM_ID`, `ID_W`, `GM_CGG`, `GM_GDS`, `STH_GM`, ... The parameters are those the table
holds (`id`, `vth`, `vdsat`, `gm`, `gmbs`, `gds`, `cgg`, `cgs`, `cgd`, `cbg`, `cdd`, `css`, `sth`,
`sfl` under the book's upper-case names), the bias and geometry `L`, `VGS`, `VDS`, `VSB`, the width
`W` of the table's device, and the higher derivatives of the drain current that the book's
distortion analysis uses, computed on the grid: `GM2` = d GM/d VGS, `GM3`, `GDS2` = d GDS/d VDS,
`GDS3`, `X11` = d GM/d VDS, `X21`, `X12`.

- **At a bias point:** keywords `L`, `VGS`, `VDS`, `VSB`, each a number or an array. Arrays
  broadcast: two of the same length give values pair by pair (the book's `diag(lookup(...))`),
  `VGS=vgs[:, None], VDS=vds[None, :]` gives a grid. Defaults: the shortest `L`, `VDS` half the
  table's largest (or the `vds_default` given to `Device`), `VSB = 0`, and all of the table's VGS
  as the last dimension.
- **As a function of another ratio:** that ratio as the keyword, `GM_ID=15` or `ID_W=jd`, with `L`,
  `VDS` and `VSB` as above. Both ratios are followed along VGS and `out` is interpolated where the
  keyword's ratio has the value (`METHOD="pchip"`, the default, or `"linear"`). As in the book,
  `GM_ID` is searched on the strong-inversion side of its maximum and `GM_CGG`, `GM_CGS` on the
  weak-inversion side of theirs; any other ratio must cross the value once (a `VGS` array, if given,
  limits the search to its range) or `lookup` refuses. Where the device does not reach the value
  the result is NaN.

## `lookup_vgs(**kwargs)`

The gate-source voltage at an inversion level or current density (`GM_ID=`, `ID_W=` or another
ratio). With `VDS` and `VSB` the source voltage is known. With `VDB` and `VGB` instead it is not
(the tail of a differential pair, the middle of a cascode): the source sits where the device
reaches the ratio, and `VSB = VGB - VGS`.

## Interpolation

The book interpolates linearly in all four dimensions of its table. Here that holds along VGS and
VDS. Along L and VSB, a positive quantity is interpolated on a logarithmic scale, along L over
log L as well: this is exact for what follows a power of L or an exponential of the threshold
voltage. A lookup by a ratio is made at the grid's own L, VSB and VDS around the point and
interpolated at that ratio, not at a fixed VGS. Against ngspice, a table whose lengths are 40 %
apart then stays within about 1 % of the simulator, where blending the neighbouring curves at a fixed
VGS is off by 10 % and more in weak inversion and for short channels.

## Table contents

The generator's `NgspiceSimulator` saves what the lookups need: with `parameters_to_save` including
`css`, `sth` and `sfl`, the source capacitance and the drain current's thermal and flicker noise
densities (PSP's `sid` and `sfl`). `TransistorSweep` takes `vbs` as a list of voltages as well as a
`(start, stop, step)` tuple, and `model` for a netlist model name other than the table's key (one
model characterized twice, e.g. with `rfmode=1`). The table records its temperature.
