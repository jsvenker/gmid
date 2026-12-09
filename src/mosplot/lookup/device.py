"""Lookups in the style of Jespers and Murmann's lookup() and lookupVGS() on a Mosplot table.

"Systematic Design of Analog CMOS Circuits" (Jespers and Murmann, 2017, Appendix 2) reads its
tables through two functions: lookup(), which returns a parameter or a ratio of two at a bias
point, or one ratio as a function of another, and lookupVGS(), which returns the gate-source
voltage of an inversion level or current density. `Device` gives both on a table of
`LookupTableGenerator`:

    nch = Device("sg13g2_lv_tt_27C.npz", "sg13_lv_nmos")
    jd  = nch.lookup("ID_W", GM_ID=15, VDS=0.6, L=0.13e-6)      # A/m
    vgs = nch.lookup_vgs(GM_ID=15, VDS=0.6, L=0.13e-6)          # V

Everything is in SI units (lengths and widths in metres, so ID_W is in A/m) and in
magnitudes: VGS, VDS and VSB are positive for an n-channel and a p-channel device alike, VSB
being the reverse bias of the bulk.

Between the table's grid points the book interpolates linearly in all four dimensions. Here
that holds along VGS and VDS. Along L and VSB a positive quantity is interpolated on a
logarithmic scale, along L over log L as well, which is exact for what follows a power of L or
an exponential of the threshold voltage; and a lookup by a ratio is made at the grid's own L,
VSB and VDS around the point and interpolated at that ratio, not at a fixed VGS. A table with
lengths 40 % apart then stays within about 1 % of the simulator in weak inversion too, where
blending the neighbouring curves at a fixed VGS is off by 10 % and more.
"""

from __future__ import annotations

import itertools
import os
from collections import OrderedDict

import numpy as np
from scipy.interpolate import PchipInterpolator

from mosplot.table import load_lookup_table

# Book names of the table's parameters; all are magnitudes here
_TABLE_NAMES = {
    "ID": "id", "VT": "vth", "VDSAT": "vdsat", "GM": "gm", "GMB": "gmbs", "GDS": "gds",
    "CGG": "cgg", "CGS": "cgs", "CGD": "cgd", "CBG": "cbg", "CDD": "cdd", "CSS": "css",
    "STH": "sth", "SFL": "sfl",
}
_SIGNED = ("VT", "VDSAT")  # stored negative for a p-channel device
_AXES = ("L", "VSB", "VGS", "VDS")  # order of the table's dimensions
# Derivatives of the drain current beyond gm and gds, taken on the grid:
# name: (parameter differentiated, axes it is differentiated along)
_DERIVATIVES = {
    "GM2": ("GM", ("VGS",)), "GM3": ("GM", ("VGS", "VGS")),
    "GDS2": ("GDS", ("VDS",)), "GDS3": ("GDS", ("VDS", "VDS")),
    "X11": ("GM", ("VDS",)), "X21": ("GM", ("VGS", "VDS")), "X12": ("GDS", ("VGS", "VDS")),
}
# Ratios that pass through a maximum along VGS: the side of it that a lookup by them uses
_BRANCH = {"GM_ID": "right", "GM_CGG": "left", "GM_CGS": "left"}
_CACHE_SIZE = 8


class Device:
    """One device of a lookup table, read as the book reads its nch and pch structures.

    lookup_table : the table (dict) or the path of its .npz file
    name         : the device's name in the table
    vds_default  : VDS of lookups that give none; default: half the table's largest VDS

    Attributes: L, VGS, VDS, VSB (the table's axes, ascending magnitudes), W (width the table
    was made with, m), NFING (its fingers), TEMP (K, None if the table does not say), INFO.

    Parameters: ID, VT, VDSAT, GM, GMB, GDS, CGG, CGS, CGD, CBG, CDD, CSS, STH, SFL as far as
    the table holds them (STH and SFL: thermal noise density of the drain current, and its
    flicker noise density at 1 Hz, A^2/Hz); the bias and geometry L, VGS, VDS, VSB and W; and
    the higher derivatives of the drain current GM2 = d GM/d VGS, GM3 = d2 GM/d VGS2,
    GDS2 = d GDS/d VDS, GDS3, X11 = d GM/d VDS, X21 = d2 GM/d VGS d VDS and
    X12 = d2 GDS/d VGS d VDS. A ratio is two of them joined by an underscore: GM_ID, ID_W,
    GM_CGG, STH_GM, GM2_GM.
    """

    def __init__(self, lookup_table, name, *, vds_default=None):
        if isinstance(lookup_table, (str, os.PathLike)):
            lookup_table = load_lookup_table(os.fspath(lookup_table))
        dev = lookup_table[name]
        self.name = name
        self.INFO = lookup_table.get("description", "")
        self.model = dev.get("model_name", name)
        parameters = dev["device_parameters"]
        self.W = float(parameters["w"])
        self.NFING = int(parameters.get("ng", parameters.get("nf", 1)))
        temperature = lookup_table.get("temperature")
        self.TEMP = None if temperature is None else float(temperature) + 273.15
        self.polarity = "p" if np.sum(dev["vgs"]) < 0 else "n"

        axes = [np.asarray(dev["length"], dtype=float)] + [
            np.abs(np.asarray(dev[key], dtype=float)) for key in ("vbs", "vgs", "vds")
        ]
        orders = [np.argsort(axis, kind="stable") for axis in axes]
        self._sorted = [bool(np.all(order == np.arange(len(order)))) for order in orders]
        self._orders = orders
        self.L, self.VSB, self.VGS, self.VDS = (axis[order] for axis, order in zip(axes, orders))
        self._grid = (self.L, self.VSB, self.VGS, self.VDS)
        for axis_name, axis in zip(_AXES, self._grid):
            if len(axis) > 1 and not np.all(np.diff(axis) > 0):
                raise ValueError(f"{name}: the {axis_name} axis of the table repeats a value")
        self._dev = dev
        self._arrays = {}
        self._cache = OrderedDict()
        self.vds_default = float(self.VDS[-1] / 2 if vds_default is None else vds_default)

    def __repr__(self):
        um = 1e6
        return (
            f"Device({self.name!r}, {self.polarity}-channel, W = {self.W * um:g} um in {self.NFING} "
            f"finger(s), L = {self.L[0] * um:g}..{self.L[-1] * um:g} um, VGS to {self.VGS[-1]:g} V, "
            f"VDS to {self.VDS[-1]:g} V, VSB to {self.VSB[-1]:g} V)"
        )

    # --- the table's data -------------------------------------------------------------------

    @property
    def parameters(self):
        """Names that lookup() takes on their own or as half of a ratio."""
        stored = [name for name, key in _TABLE_NAMES.items() if key in self._dev]
        derived = [name for name, (base, _) in _DERIVATIVES.items() if base in stored]
        return stored + derived + list(_AXES) + ["W"]

    def _array(self, name):
        """A parameter on the grid (L, VSB, VGS, VDS)."""
        if name in self._arrays:
            return self._arrays[name]
        if name in _DERIVATIVES:
            if name in self._cache:
                self._cache.move_to_end(name)
                return self._cache[name]
            base, along = _DERIVATIVES[name]
            data = np.asarray(self._array(base), dtype=float)
            for axis_name in along:
                axis = _AXES.index(axis_name)
                data = np.gradient(data, self._grid[axis], axis=axis, edge_order=2)
            if name == "X11":  # the mean of d GM/d VDS and d GDS/d VGS, the same in theory
                other = np.gradient(np.asarray(self._array("GDS"), dtype=float), self.VGS, axis=2, edge_order=2)
                data = 0.5 * (data + other)
            self._cache[name] = data.astype(np.float32)
            while len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)
            return self._cache[name]
        if name not in _TABLE_NAMES or _TABLE_NAMES[name] not in self._dev:
            raise KeyError(f"{self.name} has no {name}; it has {', '.join(self.parameters)}")
        data = np.asarray(self._dev[_TABLE_NAMES[name]])
        if data.shape != tuple(len(axis) for axis in self._grid):
            raise ValueError(f"{self.name}: {name} has shape {data.shape}, not that of the axes")
        for axis, (order, is_sorted) in enumerate(zip(self._orders, self._sorted)):
            if not is_sorted:
                data = np.take(data, order, axis=axis)
        if name in _SIGNED:
            data = np.abs(data)
        self._arrays[name] = data
        return data

    def _snap(self, values, axis):
        """Values within rounding of an end of the axis, set on it: 0.13e-6 is not 0.13 * 1e-6."""
        values = np.asarray(values, dtype=float)
        low, high = axis[0], axis[-1]
        tolerance = 1e-9 * max(high - low, abs(high), 1e-30)
        values = np.where(np.abs(values - low) <= tolerance, low, values)
        return np.where(np.abs(values - high) <= tolerance, high, values)

    def _bracket(self, values, axis, logarithmic=False):
        """Grid points around each value: lower index, upper index and the upper one's weight
        (NaN outside the axis). `logarithmic` measures the distance on a logarithmic scale."""
        values = np.asarray(values, dtype=float)
        if len(axis) == 1:
            zero = np.zeros(values.shape, dtype=int)
            return zero, zero, np.where(values == axis[0], 0.0, np.nan)
        lower = np.clip(np.searchsorted(axis, values, side="right") - 1, 0, len(axis) - 2)
        if logarithmic and axis[0] > 0:
            with np.errstate(invalid="ignore", divide="ignore"):
                weight = (np.log(values) - np.log(axis[lower])) / (np.log(axis[lower + 1]) - np.log(axis[lower]))
        else:
            weight = (values - axis[lower]) / (axis[lower + 1] - axis[lower])
        outside = (values < axis[0]) | (values > axis[-1]) | ~np.isfinite(values)
        return lower, lower + 1, np.where(outside, np.nan, weight)

    def _split(self, name):
        """A name as (numerator, denominator); the denominator is None for a single parameter."""
        name = name.upper()
        if "_" not in name:
            return name, None
        numerator, _, denominator = name.partition("_")
        return numerator, denominator

    def _points(self, name, L, VSB, VGS, VDS):
        """A parameter at points (arrays of one shape): linear along VGS and VDS, then between
        the grid's lengths and bulk voltages as `_blend` does."""
        shape = np.shape(L)
        if name == "W":
            return np.full(shape, self.W)
        if name in _AXES:
            return np.asarray((L, VSB, VGS, VDS)[_AXES.index(name)], dtype=float)
        data = self._array(name)
        L, VSB, VGS, VDS = (np.ravel(v) for v in (L, VSB, VGS, VDS))
        l0, l1, tl = self._bracket(L, self.L, logarithmic=True)
        b0, b1, tb = self._bracket(VSB, self.VSB)
        g0, g1, tg = self._bracket(VGS, self.VGS)
        d0, d1, td = self._bracket(VDS, self.VDS)
        corners = np.empty((2, 2, len(L)))
        for a, il in enumerate((l0, l1)):
            for b, ib in enumerate((b0, b1)):
                corners[a, b] = (
                    (1 - tg) * (1 - td) * data[il, ib, g0, d0] + (1 - tg) * td * data[il, ib, g0, d1]
                    + tg * (1 - td) * data[il, ib, g1, d0] + tg * td * data[il, ib, g1, d1]
                )
        return _blend(corners, tl, tb).reshape(shape)

    def _curve(self, name, il, ib, idx):
        """A parameter along VGS at one grid point of L, VSB and VDS."""
        if name == "W":
            return np.full(len(self.VGS), self.W)
        if name == "VGS":
            return self.VGS
        if name in _AXES:
            return np.full(len(self.VGS), {"L": self.L[il], "VSB": self.VSB[ib], "VDS": self.VDS[idx]}[name])
        return np.asarray(self._array(name)[il, ib, :, idx], dtype=float)

    def _ratio(self, getter, name, *args):
        numerator, denominator = self._split(name)
        values = getter(numerator, *args)
        if denominator is None:
            return values
        with np.errstate(divide="ignore", invalid="ignore"):
            return values / getter(denominator, *args)

    # --- lookups ----------------------------------------------------------------------------

    def lookup(self, out, **kwargs):
        """A parameter or ratio at a bias point, or as a function of another ratio.

        out : name of the parameter or ratio wanted, e.g. "ID", "GM_ID", "ID_W", "GM_CGG".

        At a bias point: keywords L, VGS, VDS and VSB, each a number or an array; arrays are
        broadcast against each other, so two of the same length give values pair by pair and
        `VGS=vgs[:, None], VDS=vds[None, :]` gives a grid. Defaults: the shortest L, the
        device's vds_default, VSB = 0, and all of the table's VGS as a last dimension.

        As a function of another ratio: that ratio as the keyword, e.g. `GM_ID=15` or
        `ID_W=jd`, with L, VDS and VSB as above. Both ratios are followed along VGS and `out`
        is interpolated where the keyword's ratio has the given value (METHOD: "pchip", the
        default, or "linear"). GM_ID is searched on the strong-inversion side of its maximum,
        GM_CGG and GM_CGS on the weak-inversion side of theirs; any other ratio must cross the
        value once (a VGS array, if given, limits the search to its range). Where a device
        does not reach the value the result is NaN.
        """
        keywords = {key.upper(): value for key, value in kwargs.items()}
        method = str(keywords.pop("METHOD", "pchip")).lower()
        if method not in ("pchip", "linear"):
            raise ValueError("METHOD is 'pchip' or 'linear'")
        ratios = [key for key in keywords if key not in _AXES]
        if len(ratios) > 1:
            raise ValueError(f"lookup takes one ratio to look up by, not {ratios}")
        L = self._snap(keywords.get("L", self.L[0]), self.L)
        VDS = self._snap(keywords.get("VDS", self.vds_default), self.VDS)
        VSB = self._snap(keywords.get("VSB", 0.0), self.VSB)
        if ratios:
            return self._cross(out.upper(), ratios[0], keywords[ratios[0]], L, VSB, VDS, keywords.get("VGS"), method)
        if "VGS" in keywords:
            L, VSB, VGS, VDS = np.broadcast_arrays(L, VSB, self._snap(keywords["VGS"], self.VGS), VDS)
        else:
            L, VSB, VDS = (np.asarray(v)[..., None] for v in np.broadcast_arrays(L, VSB, VDS))
            L, VSB, VGS, VDS = np.broadcast_arrays(L, VSB, self.VGS, VDS)
        result = self._ratio(self._points, out, L, VSB, VGS, VDS)
        return float(result) if np.ndim(result) == 0 else result

    def lookup_vgs(self, **kwargs):
        """VGS at an inversion level (GM_ID) or current density (ID_W), or another ratio.

        With VDS and VSB (and L): the source voltage is known. With VDB and VGB instead: it is
        not, as at the tail of a differential pair or between two stacked devices; the source
        then sits where the device reaches the given ratio, and VSB = VGB - VGS.
        Defaults and METHOD as for lookup().
        """
        keywords = {key.upper(): value for key, value in kwargs.items()}
        if ("VGB" in keywords) != ("VDB" in keywords):
            raise ValueError("lookup_vgs takes VGB and VDB together")
        if "VGB" not in keywords:
            return self.lookup("VGS", **keywords)
        if "VDS" in keywords or "VSB" in keywords:
            raise ValueError("lookup_vgs takes VDS and VSB, or VDB and VGB")
        method = str(keywords.pop("METHOD", "pchip")).lower()
        VGB, VDB = keywords.pop("VGB"), keywords.pop("VDB")
        L = self._snap(keywords.pop("L", self.L[0]), self.L)
        if len(keywords) != 1:
            raise ValueError("lookup_vgs takes one ratio to look up by, such as GM_ID or ID_W")
        (ratio, wanted), = keywords.items()
        L, VGB, VDB, wanted = np.broadcast_arrays(L, VGB, VDB, wanted)
        step = float(np.min(np.diff(self.VGS)))
        result = np.full(L.shape, np.nan)
        for index in np.ndindex(L.shape):
            # the source from its highest voltage down: VGS rises along the way
            vsb = np.arange(self.VSB[-1], self.VSB[0] - step / 2, -step)
            vgs, vds = VGB[index] - vsb, VDB[index] - vsb
            inside = (vgs >= self.VGS[0]) & (vgs <= self.VGS[-1]) & (vds >= self.VDS[0]) & (vds <= self.VDS[-1])
            if np.count_nonzero(inside) < 2:
                continue
            vsb, vgs, vds = vsb[inside], vgs[inside], vds[inside]
            x = self._ratio(self._points, ratio, np.full(vsb.shape, L[index]), vsb, vgs, vds)
            result[index] = _interpolate(x, vgs, np.atleast_1d(wanted[index]), ratio, method)[0]
        return float(result) if result.ndim == 0 else result

    def _cross(self, out, ratio, wanted, L, VSB, VDS, vgs_range, method):
        L, VSB, VDS, wanted = np.broadcast_arrays(L, VSB, VDS, np.asarray(wanted, dtype=float))
        shape = L.shape
        L, VSB, VDS, wanted = (np.ravel(v) for v in (L, VSB, VDS, wanted))
        along = slice(None)
        if vgs_range is not None:
            low, high = np.min(vgs_range), np.max(vgs_range)
            along = (self.VGS >= low - 1e-12) & (self.VGS <= high + 1e-12)
        biases, inverse = np.unique(np.stack([L, VSB, VDS], axis=-1), axis=0, return_inverse=True)
        inverse = np.ravel(inverse)
        l0, l1, tl = self._bracket(biases[:, 0], self.L, logarithmic=True)
        b0, b1, tb = self._bracket(biases[:, 1], self.VSB)
        d0, d1, td = self._bracket(biases[:, 2], self.VDS)
        curves = {}  # x and y along VGS at the grid points used, read once each

        def at_grid_point(il, ib, idx, values):
            key = (int(il), int(ib), int(idx))
            if key not in curves:
                curves[key] = (self._ratio(self._curve, ratio, *key)[along], self._ratio(self._curve, out, *key)[along])
            return _interpolate(*curves[key], values, ratio, method)

        result = np.full(wanted.shape, np.nan)
        for row in range(len(biases)):
            members = np.nonzero(inverse == row)[0]
            if not np.isfinite(tl[row] + tb[row] + td[row]):
                continue  # outside the table
            values = wanted[members]
            corners = np.empty((2, 2, len(members)))
            for (a, il, wl), (b, ib, wb) in itertools.product(
                ((0, l0[row], 1 - tl[row]), (1, l1[row], tl[row])), ((0, b0[row], 1 - tb[row]), (1, b1[row], tb[row]))
            ):
                if wl == 0 or wb == 0:  # on the grid along this axis: the other side is not needed
                    corners[a, b] = 1.0
                    continue
                low = at_grid_point(il, ib, d0[row], values) if td[row] < 1 else 0.0
                high = at_grid_point(il, ib, d1[row], values) if td[row] > 0 else 0.0
                corners[a, b] = (1 - td[row]) * low + td[row] * high
            result[members] = _blend(corners, np.full(len(members), tl[row]), np.full(len(members), tb[row]))
        result = result.reshape(shape)
        return float(result) if result.ndim == 0 else result


def _blend(corners, tl, tb):
    """Values between two lengths and two bulk voltages: `corners[a, b]` at the lower (0) and
    upper (1) length and bulk voltage, `tl` and `tb` the weights of the upper ones. Positive
    values are interpolated on a logarithmic scale, others linearly."""
    weights = np.array([[(1 - tl) * (1 - tb), (1 - tl) * tb], [tl * (1 - tb), tl * tb]])
    used = weights != 0
    with np.errstate(divide="ignore", invalid="ignore"):
        positive = np.all((corners > 0) | ~used, axis=(0, 1))
        logarithmic = np.exp(np.sum(np.where(used, weights * np.log(np.where(used & (corners > 0), corners, 1.0)), 0.0), axis=(0, 1)))
        linear = np.sum(np.where(used, weights * corners, 0.0), axis=(0, 1))
    result = np.where(positive, logarithmic, linear)
    return np.where(np.isfinite(tl + tb), result, np.nan)


def _strictly_increasing(x, y):
    """The points of a rising curve, without those that do not exceed all before them."""
    keep = np.concatenate(([True], x[1:] > np.maximum.accumulate(x)[:-1]))
    return x[keep], y[keep]


def _interpolate(x, y, wanted, ratio, method):
    """y where x has the wanted values; x and y run along rising VGS."""
    result = np.full(np.shape(wanted), np.nan)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if len(x) < 2:
        return result
    branch = _BRANCH.get(ratio.upper())
    if branch == "right":  # falling from the maximum on
        start = int(np.argmax(x))
        xs, ys = _strictly_increasing(-x[start:], y[start:])
        return _interpolate_monotonic(-xs[::-1], ys[::-1], wanted, method)
    if branch == "left":  # rising up to the maximum
        stop = int(np.argmax(x)) + 1
        xs, ys = _strictly_increasing(x[:stop], y[:stop])
        return _interpolate_monotonic(xs, ys, wanted, method)
    steps = np.diff(x)
    if np.all(steps > 0):
        return _interpolate_monotonic(x, y, wanted, method)
    if np.all(steps < 0):
        return _interpolate_monotonic(x[::-1], y[::-1], wanted, method)
    for index, value in enumerate(np.ravel(wanted)):
        crossings = np.nonzero(np.diff(np.sign(x - value)) != 0)[0]
        if len(crossings) == 0:
            continue
        if len(crossings) > 1 and not np.any(x == value):
            raise ValueError(
                f"{ratio} has the value {value:g} at more than one VGS: give lookup a VGS array "
                "that limits the search to one of them"
            )
        # the monotonic stretch of the curve around the crossing
        first = last = int(crossings[0])
        rising = x[first + 1] > x[first]
        while first > 0 and (x[first] > x[first - 1]) == rising and x[first] != x[first - 1]:
            first -= 1
        while last < len(x) - 1 and (x[last + 1] > x[last]) == rising and x[last + 1] != x[last]:
            last += 1
        xs, ys = x[first:last + 1], y[first:last + 1]
        if not rising:
            xs, ys = xs[::-1], ys[::-1]
        result.flat[index] = _interpolate_monotonic(xs, ys, np.array([value]), method)[0]
    return result


def _interpolate_monotonic(x, y, wanted, method):
    """y at the wanted x for strictly rising x; NaN outside its range."""
    wanted = np.asarray(wanted, dtype=float)
    if len(x) < 2:
        return np.full(wanted.shape, np.nan)
    if method == "linear":
        return np.interp(wanted, x, y, left=np.nan, right=np.nan)
    return PchipInterpolator(x, y, extrapolate=False)(wanted)


def lookup(device, out, **kwargs):
    """`device.lookup(out, ...)`, written as the book writes it: lookup(nch, "ID_W", GM_ID=15)."""
    return device.lookup(out, **kwargs)


def lookup_vgs(device, **kwargs):
    """`device.lookup_vgs(...)`, written as the book writes it: lookup_vgs(nch, GM_ID=15)."""
    return device.lookup_vgs(**kwargs)
