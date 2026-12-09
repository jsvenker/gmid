"""Book-style lookups (mosplot.lookup) against the closed-form model of the synthetic table."""

import numpy as np
import pytest
from scipy.optimize import brentq

import synthetic as syn
from mosplot.lookup import Device, lookup, lookup_vgs
from mosplot.lookup.device import _interpolate


@pytest.fixture(scope="module")
def nch(lookup_table):
    return Device(lookup_table, "nch")


@pytest.fixture(scope="module")
def pch(lookup_table):
    return Device(lookup_table, "pch")


class TestBiasPointLookup:
    def test_grid_point_is_exact(self, nch):
        truth = syn.analytic_point(200e-9, 0.8, 0.6, -0.3)
        assert nch.lookup("ID", L=200e-9, VGS=0.8, VDS=0.6, VSB=0.3) == pytest.approx(truth["id"], rel=1e-9)
        assert nch.lookup("GM_ID", L=200e-9, VGS=0.8, VDS=0.6, VSB=0.3) == pytest.approx(truth["gmid"], rel=1e-9)

    def test_between_grid_points(self, nch):
        # id is linear in vds, so exact there; quadratic in vgs, so within the chord's error
        truth = syn.analytic_point(200e-9, 0.8, 0.63, 0.0)
        assert nch.lookup("ID", L=200e-9, VGS=0.8, VDS=0.63) == pytest.approx(truth["id"], rel=1e-9)
        truth = syn.analytic_point(200e-9, 0.81, 0.6, 0.0)
        assert nch.lookup("ID", L=200e-9, VGS=0.81, VDS=0.6) == pytest.approx(truth["id"], rel=1e-3)

    def test_ratio_by_width(self, nch):
        truth = syn.analytic_point(400e-9, 1.0, 0.6, 0.0)
        assert nch.lookup("ID_W", L=400e-9, VGS=1.0, VDS=0.6) == pytest.approx(truth["id"] / syn.WIDTH, rel=1e-9)

    def test_arrays_broadcast(self, nch):
        vgs, vds = np.array([0.6, 0.8, 1.0]), np.array([0.3, 0.6])
        grid = nch.lookup("ID", VGS=vgs[:, None], VDS=vds[None, :])
        assert grid.shape == (3, 2)
        assert grid[2, 1] == pytest.approx(syn.analytic_point(100e-9, 1.0, 0.6, 0.0)["id"], rel=1e-9)
        pairs = nch.lookup("ID", VGS=vgs, VDS=np.array([0.3, 0.6, 0.9]))
        assert pairs.shape == (3,)
        assert pairs[2] == pytest.approx(syn.analytic_point(100e-9, 1.0, 0.9, 0.0)["id"], rel=1e-9)

    def test_vgs_defaults_to_the_whole_axis(self, nch):
        curves = nch.lookup("ID", L=np.array([100e-9, 200e-9]), VDS=0.6)
        assert curves.shape == (2, len(nch.VGS))
        assert curves[1, 40] == pytest.approx(syn.analytic_point(200e-9, nch.VGS[40], 0.6, 0.0)["id"], rel=1e-9)

    def test_default_vds_is_half_the_axis(self, nch):
        assert nch.vds_default == pytest.approx(0.6)
        assert nch.lookup("ID", VGS=0.9) == pytest.approx(syn.analytic_point(100e-9, 0.9, 0.6, 0.0)["id"], rel=1e-9)

    def test_outside_the_table_is_nan(self, nch):
        assert np.isnan(nch.lookup("ID", L=50e-9, VGS=0.8))
        assert np.isnan(nch.lookup("ID", VGS=1.5))

    def test_rounding_at_the_end_of_an_axis(self, nch):
        # 0.8 * 1e-6 is one bit above the table's 800e-9
        assert np.isfinite(nch.lookup("ID", L=np.nextafter(800e-9, 1.0), VGS=0.8))

    def test_unknown_parameter(self, nch):
        with pytest.raises(KeyError, match="CGG"):
            nch.lookup("CGG", VGS=0.8)


class TestCrossLookup:
    @pytest.mark.parametrize("gmid", [5.0, 10.0, 20.0])
    def test_current_density_of_an_inversion_level(self, nch, gmid):
        truth = syn.analytic_from_gmid(200e-9, gmid, 0.6, -0.3)
        jd = nch.lookup("ID_W", GM_ID=gmid, L=200e-9, VDS=0.6, VSB=0.3)
        assert jd == pytest.approx(truth["id"] / syn.WIDTH, rel=5e-3)

    def test_length_between_grid_points(self, nch):
        # between 200 and 400 nm, interpolated over log L: id/W falls as 1/L (times a slowly varying
        # output-conductance factor), which a straight line between the neighbours overshoots by 14 %
        jd = nch.lookup("ID_W", GM_ID=10.0, L=300e-9, VDS=0.6)
        truth = syn.analytic_from_gmid(300e-9, 10.0, 0.6, 0.0)["id"] / syn.WIDTH
        assert jd == pytest.approx(truth, rel=5e-3)
        straight = 0.5 * (nch.lookup("ID_W", GM_ID=10.0, L=200e-9, VDS=0.6) + nch.lookup("ID_W", GM_ID=10.0, L=400e-9, VDS=0.6))
        assert straight / truth - 1 > 0.1

    def test_inversion_level_of_a_current_density(self, nch):
        truth = syn.analytic_from_gmid(100e-9, 8.0, 0.6, 0.0)
        assert nch.lookup("GM_ID", ID_W=truth["id"] / syn.WIDTH, L=100e-9, VDS=0.6) == pytest.approx(8.0, rel=5e-3)

    def test_vector_of_inversion_levels(self, nch):
        gmid = np.array([5.0, 10.0, 15.0])
        gain = nch.lookup("GM_GDS", GM_ID=gmid, L=400e-9, VDS=0.6)
        truth = [syn.analytic_from_gmid(400e-9, g, 0.6, 0.0) for g in gmid]
        assert gain == pytest.approx([t["gm"] / t["gds"] for t in truth], rel=5e-3)

    def test_beyond_the_reachable_inversion_level_is_nan(self, nch):
        assert np.isnan(nch.lookup("ID_W", GM_ID=1e4))

    def test_linear_method(self, nch):
        truth = syn.analytic_from_gmid(200e-9, 10.0, 0.6, 0.0)
        jd = nch.lookup("ID_W", GM_ID=10.0, L=200e-9, VDS=0.6, METHOD="linear")
        assert jd == pytest.approx(truth["id"] / syn.WIDTH, rel=3e-2)

    def test_ratio_with_two_crossings_is_refused(self):
        x = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
        y = np.arange(5.0)
        with pytest.raises(ValueError, match="more than one VGS"):
            _interpolate(x, y, np.array([1.5]), "FOO_BAR", "linear")
        # the same curve up to its maximum has one
        assert _interpolate(x[:3], y[:3], np.array([1.5]), "FOO_BAR", "linear")[0] == pytest.approx(1.5)


class TestLookupVgs:
    def test_known_source_voltage(self, nch):
        vgs = nch.lookup_vgs(GM_ID=10.0, L=200e-9, VDS=0.6, VSB=0.3)
        assert vgs == pytest.approx(0.2 + syn.vth_of_vbs(-0.3), abs=2e-3)

    def test_by_current_density(self, nch):
        truth = syn.analytic_point(200e-9, 0.75, 0.6, 0.0)
        assert nch.lookup_vgs(ID_W=truth["id"] / syn.WIDTH, L=200e-9, VDS=0.6) == pytest.approx(0.75, abs=2e-3)

    def test_unknown_source_voltage(self, nch):
        # gate and drain at 1 V above the bulk: the source settles where vov = 2 / 8
        vsb = brentq(lambda v: 1.0 - v - 0.25 - syn.vth_of_vbs(-v), 0.0, 0.6)
        assert nch.lookup_vgs(GM_ID=8.0, L=200e-9, VGB=1.0, VDB=1.0) == pytest.approx(1.0 - vsb, abs=3e-3)

    def test_needs_both_bulk_referred_voltages(self, nch):
        with pytest.raises(ValueError, match="together"):
            nch.lookup_vgs(GM_ID=8.0, VGB=1.0)


class TestPolarityAndDerivatives:
    def test_p_channel_reads_in_magnitudes(self, nch, pch):
        assert pch.polarity == "p" and nch.polarity == "n"
        assert np.all(pch.VGS >= 0) and np.all(np.diff(pch.VGS) > 0)
        arguments = dict(GM_ID=10.0, L=200e-9, VDS=0.6, VSB=0.3)
        assert pch.lookup("ID_W", **arguments) == pytest.approx(nch.lookup("ID_W", **arguments), rel=1e-9)
        assert pch.lookup("VT", VGS=0.8, VSB=0.3) == pytest.approx(syn.vth_of_vbs(-0.3), rel=1e-9)
        assert pch.lookup_vgs(GM_ID=10.0, L=200e-9, VSB=0.3) > 0

    def test_p_channel_with_the_generators_bulk_axis(self, pch):
        table = {"pch": syn.build_device_vbs_up("p")}
        up = Device(table, "pch")
        assert up.lookup("ID", VGS=0.8, VSB=0.3) == pytest.approx(pch.lookup("ID", VGS=0.8, VSB=0.3), rel=1e-9)

    def test_derivatives_of_the_drain_current(self, nch):
        length, vgs, vds = 200e-9, 0.9, 0.6
        klw = syn.KP * syn.WIDTH / length
        vov = vgs - syn.VTH0
        # gm = klw vov (1 + lambda vds): its slopes along vgs and vds
        assert nch.lookup("GM2", L=length, VGS=vgs, VDS=vds) == pytest.approx(klw * (1 + syn.lam(length) * vds), rel=1e-5)
        assert nch.lookup("X11", L=length, VGS=vgs, VDS=vds) == pytest.approx(klw * vov * syn.lam(length), rel=1e-5)
        assert nch.lookup("GM3", L=length, VGS=vgs, VDS=vds) == pytest.approx(0.0, abs=1e-6 * klw)

    def test_functions_as_the_book_writes_them(self, nch):
        assert lookup(nch, "ID_W", GM_ID=10.0) == nch.lookup("ID_W", GM_ID=10.0)
        assert lookup_vgs(nch, GM_ID=10.0) == nch.lookup_vgs(GM_ID=10.0)
