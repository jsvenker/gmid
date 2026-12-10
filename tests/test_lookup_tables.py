"""Tables of devices that are not MOS transistors: interpolation, inversion and the noise figure."""

import math

import numpy as np
import pytest

from mosplot.lookup import Table, load_tables, save_tables
from mosplot.lookup.device_table import BOLTZMANN, REFERENCE_TEMPERATURE


def bilinear_table():
    x = np.array([0.0, 1.0, 3.0, 4.0])
    y = np.array([-1.0, 0.0, 2.0])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    return Table("bilinear", {"x": x, "y": y}, {"f": 2 + 3 * xx - yy + 0.5 * xx * yy}), lambda a, b: 2 + 3 * a - b + 0.5 * a * b


def diode_table(scale):
    v = np.round(np.arange(0.0, 0.801, 0.01), 6)
    return Table("diode", {"v": v}, {"i": 1e-15 * np.exp(v / 0.0259)}, scales={"i": scale} if scale != "lin" else {}, scale_floor={"i": 1e-18})


def test_file_round_trip_keeps_axes_quantities_and_labels(tmp_path):
    table, _ = bilinear_table()
    table.units, table.descriptions, table.attrs = {"x": "V", "f": "A"}, {"f": "a function"}, {"subckt": "dummy"}
    table.scales, table.scale_floor = {"f": "slog"}, {"f": 1e-9}
    path = tmp_path / "t.npz"
    save_tables(path, [table], {"corner": "tt", "temperature": 27})
    loaded = load_tables(path)
    assert loaded.meta["corner"] == "tt" and loaded.meta["temperature"] == 27
    back = loaded["bilinear"]
    assert list(back.axes) == ["x", "y"]
    np.testing.assert_array_equal(back.quantities["f"], table.quantities["f"])
    assert back.units == table.units and back.descriptions == table.descriptions and back.attrs == table.attrs
    assert back.scales == {"f": "slog"} and back.scale_floor == {"f": 1e-9}


def test_multilinear_interpolation_is_exact_for_a_multilinear_function():
    table, f = bilinear_table()
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 4, 50), rng.uniform(-1, 2, 50)
    np.testing.assert_allclose(table.lookup("f", x=x, y=y), f(x, y), rtol=1e-12, atol=1e-12)
    assert table.lookup("f", x=3.0, y=0.0) == pytest.approx(f(3.0, 0.0))
    assert table.lookup("f", x=[[0.5], [2.0]], y=[0.0, 1.0]).shape == (2, 2)


def test_exponential_current_needs_the_logarithmic_scale():
    midpoints = np.round(np.arange(0.005, 0.795, 0.01), 6)
    exact = 1e-15 * np.exp(midpoints / 0.0259)
    slog = diode_table("slog").lookup("i", v=midpoints)
    linear = diode_table("lin").lookup("i", v=midpoints)
    assert np.max(np.abs(slog / exact - 1)) < 5e-3
    assert np.max(np.abs(linear / exact - 1)) > 1.5e-2


def test_a_size_axis_is_interpolated_in_the_quantity_not_in_its_logarithm(tmp_path):
    # a current proportional to the width and exponential in the bias: the logarithmic scale is for the bias only
    w = np.array([1.0, 2.0, 5.0, 10.0])
    v = np.round(np.arange(0.0, 0.801, 0.01), 6)
    current = 1e-15 * w[:, None] * np.exp(v[None, :] / 0.0259)
    log = {"scales": {"i": "slog"}, "scale_floor": {"i": 1e-18}}
    plain = Table("d", {"w": w, "v": v}, {"i": current}, **log)
    sized = Table("d", {"w": w, "v": v}, {"i": current}, size_axes=["w"], **log)
    widths = np.array([1.5, 3.0, 7.0, 7.5, 9.0])
    exact = 1e-15 * widths * np.exp(0.305 / 0.0259)
    assert np.max(np.abs(sized.lookup("i", w=widths, v=0.305) / exact - 1)) < 2e-3  # what the 10 mV grid of the bias costs
    assert np.max(np.abs(plain.lookup("i", w=widths, v=0.305) / exact - 1)) > 0.05  # 5.7 % low halfway between 5 and 10
    # a failed point still poisons only the lookups that use it
    broken = current.copy()
    broken[2, 30] = np.nan  # w = 5, v = 0.30
    holed = Table("d", {"w": w, "v": v}, {"i": broken}, size_axes=["w"], **log)
    assert math.isnan(holed.lookup("i", w=3.0, v=0.30))
    assert holed.lookup("i", w=2.0, v=0.30) == pytest.approx(2e-15 * math.exp(0.30 / 0.0259))
    save_tables(tmp_path / "t.npz", [sized])
    assert load_tables(tmp_path / "t.npz")["d"].size_axes == ("w",)


def test_signed_current_passes_through_zero_between_grid_points():
    v = np.array([-1.0, 0.0, 1.0])
    table = Table("d", {"v": v}, {"i": np.array([-1e-6, 0.0, 1e-3])}, scales={"i": "slog"}, scale_floor={"i": 1e-12})
    assert table.lookup("i", v=0.0) == 0.0
    assert table.lookup("i", v=1.0) == pytest.approx(1e-3)
    assert table.lookup("i", v=-1.0) == pytest.approx(-1e-6)
    assert -1e-6 < table.lookup("i", v=-0.5) < 0 < table.lookup("i", v=0.5) < 1e-3


def test_solve_inverts_lookup_on_every_scale_and_direction():
    for scale in ("lin", "slog", "log"):
        table = diode_table(scale)
        for target in (2e-12, 3.3e-9, 1e-6):
            v = table.solve("v", "i", target)
            assert table.lookup("i", v=v) == pytest.approx(target, rel=1e-9)
    falling = Table("c", {"v": np.array([0.0, 1.0, 2.0])}, {"c": np.array([5.0, 3.0, 1.0])})
    assert falling.solve("v", "c", 2.0) == pytest.approx(1.5)
    np.testing.assert_allclose(falling.solve("v", "c", [4.0, 2.0]), [0.5, 1.5])
    with pytest.raises(ValueError, match="outside"):
        falling.solve("v", "c", 6.0)


def test_solve_holds_the_other_axes_at_their_coordinates():
    table, f = bilinear_table()
    x = table.solve("x", "f", 6.0, y=1.0)
    assert f(x, 1.0) == pytest.approx(6.0)


def test_out_of_range_raises_unless_clipped():
    table, f = bilinear_table()
    with pytest.raises(ValueError, match="outside"):
        table.lookup("f", x=4.5, y=0.0)
    assert table.lookup("f", extrapolate="clip", x=4.5, y=0.0) == pytest.approx(f(4.0, 0.0))
    with pytest.raises(TypeError, match="missing"):
        table.lookup("f", x=1.0)
    with pytest.raises(KeyError):
        table.lookup("g", x=1.0, y=0.0)


def test_a_failed_point_poisons_only_the_lookups_that_use_it():
    values = np.array([1.0, np.nan, 3.0, 4.0])
    table = Table("n", {"x": np.array([0.0, 1.0, 2.0, 3.0])}, {"q": values})
    assert table.lookup("q", x=0.0) == 1.0
    assert table.lookup("q", x=2.0) == 3.0
    assert np.isnan(table.lookup("q", x=1.0))
    assert np.isnan(table.lookup("q", x=0.5))
    assert table.lookup("q", x=2.5) == pytest.approx(3.5)


def test_a_logarithmic_axis_interpolates_in_its_logarithm():
    w = np.array([1.0, 10.0, 100.0])
    table = Table("g", {"w": w}, {"q": np.log10(w)}, scales={"w": "log"})
    assert table.lookup("q", w=math.sqrt(10)) == pytest.approx(0.5)
    assert table.solve("w", "q", 1.5) == pytest.approx(10**1.5)


def test_an_axis_with_one_value_only_accepts_that_value():
    table = Table("p", {"a": np.array([2.0]), "b": np.array([0.0, 1.0])}, {"q": np.array([[1.0, 3.0]])})
    assert table.lookup("q", a=2.0, b=0.5) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        table.lookup("q", a=3.0, b=0.5)


def test_complex_quantity_combines_real_and_imaginary_parts():
    x = np.array([0.0, 1.0])
    table = Table("y", {"x": x}, {"y_re": np.array([1.0, 3.0]), "y_im": np.array([0.0, -2.0])})
    np.testing.assert_allclose(table.complex_quantity("y"), [1 + 0j, 3 - 2j])
    assert table.complex_quantity("y", x=0.5) == pytest.approx(2 - 1j)


def test_noise_figure_is_minimal_at_the_optimum_source_impedance():
    sen, sin_, cr, ci = 3e-18, 2.6e-25, 4.4e-23, -2.2e-22  # V^2/Hz, A^2/Hz, V A/Hz, V A/Hz
    table = Table("noise", {"f": np.array([1e9, 1e10])}, {name: np.full(2, value) for name, value in zip(("sen", "sin", "cr", "ci"), (sen, sin_, cr, ci))})
    kt0 = BOLTZMANN * REFERENCE_TEMPERATURE
    r_opt, x_opt = math.sqrt(sen * sin_ - ci**2) / sin_, -ci / sin_
    f_min = 1 + (r_opt * sin_ + cr) / (2 * kt0)
    assert table.noise_figure(complex(r_opt, x_opt), f=1e9) == pytest.approx(10 * math.log10(f_min), rel=1e-12)
    for dz in (0.3 * r_opt, -0.3 * r_opt, 0.3j * r_opt, -0.3j * r_opt, 3.0 * r_opt):
        assert table.noise_figure(complex(r_opt, x_opt) + dz, f=1e9) > 10 * math.log10(f_min)
    # a pure resistance of 50 ohm: the formula written out
    expected = 1 + (sen + 2500 * sin_ + 100 * cr) / (4 * kt0 * 50)
    assert table.noise_figure(50.0, f=1e10) == pytest.approx(10 * math.log10(expected), rel=1e-12)
