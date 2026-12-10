"""The control script and the log parser of the generator of the device tables (examples/lookup_table_generator)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "examples" / "lookup_table_generator" / "ihp_sg13g2" / "ihp_sg13g2_devices.py"
spec = importlib.util.spec_from_file_location("ihp_sg13g2_devices", PATH)
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


def test_values_given_to_ngspice_are_never_negative():
    # ngspice's compose command drops every value from the first one that starts with a minus sign, so a bias axis that
    # goes below zero must reach it shifted up and be shifted back in the script
    lines = generator.control({"v": np.array([-1.5, -0.025, 0.0, 1.5])}, np.arange(4), ["echo body"])
    compose = [line for line in lines if line.startswith("compose")]
    assert len(compose) == 2
    for line in compose:
        assert all(not token.startswith("-") for token in line.split()[3:]), line
    shifted = [float(token) for token in compose[1].split()[3:]]
    assert shifted == pytest.approx([-1.5 + generator.OFFSET, -0.025 + generator.OFFSET, generator.OFFSET, 1.5 + generator.OFFSET])
    assert f"  let a_v = a_v_v[k] - {generator.OFFSET:g}" in lines
    assert any(line.startswith("  echo R $&kk AX_V $&a_v") for line in lines)


def test_log_rows_become_scalars_vectors_and_gaps():
    log = "\n".join([
        "Doing analysis at TEMP = 27",
        "R 3 AX_V -1.5 IC 1.5e-3 S0 1 2 3 FT",
        "R 3 GM 0.02",
        "R 4 AX_V 0 IC nan",
        "not a row",
    ])
    rows = generator.parse_rows(log, ["AX_V", "IC", "S0", "FT", "GM"])
    assert set(rows) == {3, 4}
    assert rows[3]["IC"] == [1.5e-3] and rows[3]["AX_V"] == [-1.5]
    assert rows[3]["S0"] == [1.0, 2.0, 3.0]  # a vector
    assert math.isnan(rows[3]["FT"][0])  # a measurement that failed prints nothing
    assert rows[3]["GM"] == [0.02]  # a second line of the same point is merged
    assert math.isnan(rows[4]["IC"][0])


def test_chunks_partition_the_grid_and_hold_the_bias_of_their_points():
    device = generator.moscap_devices()[0]
    jobs = device.jobs(("lib", "section"), 27, "reltol=1e-3")
    grid = device.bias_grid()["v"]
    assert sorted(jobs) == list(range(121))  # 11 x 11 geometry points
    for chunks in jobs.values():
        indices = np.concatenate([chunk.indices for chunk in chunks])
        np.testing.assert_array_equal(indices, np.arange(len(grid)))
        assert all(len(chunk.indices) <= generator.CHUNK for chunk in chunks)
    first = jobs[0][0]
    assert first.deck.count("\n.options TEMP=27 TNOM=27 reltol=1e-3\n") == 1
    assert "X1 g sub sg13_moscap_n w=1u l=1u" in first.deck


def test_grid_helpers_are_exact_and_ordered():
    assert generator._range(-1, 0.5, 0.05)[0] == -1 and generator._range(-1, 0.5, 0.05)[-1] == 0.5
    assert len(generator._range(-1, 0.5, 0.05)) == 31
    joined = generator._join([0.5, 1.0], [0.0, 0.5, 0.75])
    assert joined == [0.0, 0.5, 0.75, 1.0]


def test_spikes_are_isolated_values_far_from_both_neighbours_and_nothing_else():
    v = np.arange(0.0, 1.0, 0.05)
    wall = 1e-12 * np.exp(v / 0.026)  # a diode: a factor 6.8 per step, up to 5 x 10^-4 A
    crossing = np.linspace(-1e-6, 1e-6, v.size)  # a current through zero
    leakage = np.full(v.size, 5e-12)
    assert not generator.spikes(np.vstack([wall, -wall, crossing, leakage])).any()

    spiky = np.vstack([leakage, leakage, np.full(v.size, 2e-9), np.full(v.size, 2e-12)])
    spiky[0, 7] = 2.5e-9  # 500 times its neighbours
    spiky[1, 0] = 1e-6  # at the end of the axis it has one neighbour only
    spiky[2, 5] = -1.5e-9  # the other sign, as large as the neighbours, above the floor
    spiky[3, 5] = -1.5e-12  # the same below the floor: noise
    found = generator.spikes(spiky)
    assert [tuple(index) for index in np.argwhere(found)] == [(0, 7), (2, 5)]

    holes = np.full((1, v.size), 2e-9)
    holes[0, 4], holes[0, 6] = np.nan, np.nan
    holes[0, 5] = 5e-6
    assert not generator.spikes(holes).any()  # neighbours that failed leave nothing to compare with

    grid = np.full((1, 8, 9), 3e-12)
    grid[0, 3, 4] = 7e-8
    assert np.argwhere(generator.spikes(grid)).tolist() == [[0, 3, 4]]  # found along both axes, and its neighbours stay clean


def test_a_spurious_solution_is_rerun_with_other_options_and_discarded_when_none_helps(monkeypatch, tmp_path):
    class Fake(generator.Device):
        key = subckt = "fake"
        names = ["I_A"]
        current_names = ("I_A",)
        geometry = []
        bias = [("v", [0.1 * k for k in range(12)], "V")]

        def circuit(self, geometry):
            return []

        def point(self):
            return []

        def finish(self, raw, axes, temperature):
            return {"i_a": raw["I_A"]}, {"i_a": "A"}, {}, {}, {}

    # which option sets give the spurious 3 uA at a point: index 3 only the first, index 6 the first two, index 9 all
    bad = {3: ["BASE"], 6: ["BASE", generator.TIGHT], 9: ["BASE", generator.TIGHT, generator.MEDIUM, generator.DEFAULT, generator.RESCUE]}
    runs = []

    def fake_run(job, workdir):
        options = job.deck.split(".options TEMP=27 TNOM=27 ")[1].split("\n")[0]
        runs.append((options, len(job.indices)))
        lines = []
        for k in job.indices:
            lines.append(f"R {k} AX_V {0.1 * k:.9g}")
            lines.append(f"R {k} I_A {3e-6 if options in bad.get(int(k), []) else 2e-12:.9g}")
        return "\n".join(lines)

    monkeypatch.setattr(generator, "run_job", fake_run)
    messages = []
    table = generator.solve_device(Fake(), ("lib", "section"), 27, "BASE", 1, str(tmp_path), report=messages.append)
    current = table.quantities["i_a"]
    assert math.isnan(current[9]) and np.all(np.delete(current, 9) == 2e-12)
    assert table.attrs["spikes_repaired"] == 2 and table.attrs["spikes_discarded"] == 1 and table.attrs["points_without_result"] == 1
    # the points were re-run one by one, in the order of REPAIR, and only the ones still spurious went on to the next set
    assert runs[1:] == [(generator.TIGHT, 1)] * 3 + [(generator.MEDIUM, 1)] * 2 + [(generator.DEFAULT, 1), (generator.RESCUE, 1)]
    assert any("3 spurious solutions" in message and "2 repaired" in message for message in messages)
