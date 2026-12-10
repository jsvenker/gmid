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
    assert sorted(jobs) == list(range(36))  # 6 x 6 geometry points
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
