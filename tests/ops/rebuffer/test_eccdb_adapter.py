# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
from dreamplace.ops.placeio_eccdb.place_io import ColumnarPlaceTable, _ZippedRows
from dreamplace.ops.rebuffer.pydb_adapter import _as_libcell_info, _buffer_metadata


def test_lazy_eccdb_master_rows_are_reusable():
    rows = _ZippedRows(["BUF", "INV"], [0, 1], [2, 3], [4, 5])
    for _ in range(2):
        values = _as_libcell_info(rows)
        np.testing.assert_array_equal(values, [[0, 2, 4], [1, 3, 5]])
        assert values.dtype == np.float64 and values.flags.c_contiguous


@pytest.mark.parametrize(
    "clocks,driver,output,expected",
    [
        (["clk"], -1, 2, False),  # Clock output is deliberately absent from STA.
        (["clk"], 2, 2, True),  # Existing driver stays visible to the planner.
        (["other"], -1, 2, True),  # Missing data drivers remain errors.
        (["clk"], -1, 1, True),  # A CSR fallback sink is not a confirmed output.
    ],
)
def test_clock_boundary_uses_physical_driver_and_preserves_filtered_timing(
    clocks, driver, output, expected
):
    geometry = SimpleNamespace(
        net_names=["data", "clk"],
        flat_net2pin_map=np.array([0, 1, 2, 3, 4]),
        flat_net2pin_start_map=np.array([0, 2, 5]),
        flat_node2pin_start_map=np.array([0, 1, 3, 4, 5]),
        pin2node_map=np.array([0, 1, 1, 2, 3]),
    )
    timing = SimpleNamespace(
        clock_net_names=clocks,
        net2driver_pin_map=np.array([0, driver]),
        flat_inst_arcs_by_level=np.array([[1, output, 0, 0, 0, 0, 0, 1]]),
        inst_main_id=np.array([0, 1, 0, 0]),
        buffer_main_type_candidate_indices=[1],
    )
    table = ColumnarPlaceTable(geometry, timing, None)
    flags, _ = _buffer_metadata(table, 4)
    np.testing.assert_array_equal(flags, [False, expected, False, False])
    np.testing.assert_array_equal(table.net2driver_pin_map, [0, driver])
    np.testing.assert_array_equal(table.flat_net2pin_map, [0, 1, 2, 3, 4])


def test_repair_counts_cell_hops_across_sparse_sta_levels_and_reconvergence():
    # Clock launch to pin 0, input 1 -> 2, then 3 -> 5 and 4 -> 5.
    # Pin 4 is disconnected and must not read the driver of the last net.
    geometry = SimpleNamespace(
        pin2node_map=np.arange(6),
        pin2net_map=np.array([0, 0, 1, 1, -1, 2]),
    )
    timing = SimpleNamespace(
        net2driver_pin_map=np.array([0, 2, 5]),
        flat_inst_arcs_by_level=np.array(
            [
                [0, 0, 0, 0, 0, 1, 0, 0],
                [1, 2, 0, 0, 0, 0, 0, 1],
                [3, 5, 0, 0, 0, 0, 0, 2],
                [4, 5, 0, 0, 0, 0, 0, 2],
            ]
        ),
        flat_inst_arcs_by_level_start=np.array([0, 1, 1, 1, 2, 2, 4]),
    )
    table = ColumnarPlaceTable(geometry, timing, None)
    original = {"pin_rank": np.array([0, 0, 3, 0, 0, 5])}
    _, repair = table.repair_design_inputs({}, original, repair_net_tree=False)
    np.testing.assert_array_equal(repair["pin_rank"], [0, 0, 1, 0, 0, 2])
    np.testing.assert_array_equal(original["pin_rank"], [0, 0, 3, 0, 0, 5])


@pytest.mark.parametrize("protect_clocks", [True, False])
def test_repair_recovers_only_verified_and_protected_clock_drivers(protect_clocks):
    geometry = SimpleNamespace(
        net_names=["root", "gate", "undriven", "unprotected", "data"],
        flat_net2pin_map=np.arange(10),
        flat_net2pin_start_map=np.arange(0, 11, 2),
        pin2net_map=np.repeat(np.arange(5), 2),
        pin2node_map=np.arange(10),
    )
    timing = SimpleNamespace(
        clock_net_names=["root", "gate", "undriven", "unprotected"],
        start_points=np.array([0, 6, 8]),
        net2driver_pin_map=np.full(5, -1, dtype=np.int32),
        flat_inst_arcs_by_level=np.array([[1, 2, 0, 0, 0, 0, 0, 1]]),
    )
    table = ColumnarPlaceTable(geometry, timing, None)
    design = {"net2driver_pin_map": timing.net2driver_pin_map}
    payload = {"clock_pins": np.array([1, 3, 5, 9])}
    view, result = table.repair_design_inputs(
        design, payload, repair_net_tree=protect_clocks
    )
    expected = [0, 2, -1, -1, -1] if protect_clocks else [-1] * 5
    np.testing.assert_array_equal(view["net2driver_pin_map"], expected)
    np.testing.assert_array_equal(table.net2driver_pin_map, [-1] * 5)
    assert result is payload


@pytest.mark.parametrize("field", ["clock_pins", "start_points"])
@pytest.mark.parametrize("invalid", [-1, 2])
def test_repair_rejects_out_of_range_clock_indices(field, invalid):
    geometry = SimpleNamespace(
        net_names=["clk"],
        flat_net2pin_map=np.array([1, 0]),
        flat_net2pin_start_map=np.array([0, 2]),
        pin2net_map=np.array([0, 0]),
        pin2node_map=np.arange(2),
    )
    timing = SimpleNamespace(
        clock_net_names=["clk"],
        start_points=np.array([invalid if field == "start_points" else 1]),
        net2driver_pin_map=np.array([-1]),
        flat_inst_arcs_by_level=[],
    )
    table = ColumnarPlaceTable(geometry, timing, None)
    design = {"net2driver_pin_map": timing.net2driver_pin_map}
    payload = {"clock_pins": np.array([invalid if field == "clock_pins" else 0])}
    with pytest.raises(ValueError, match=field):
        table.repair_design_inputs(design, payload, repair_net_tree=True)
    np.testing.assert_array_equal(table.net2driver_pin_map, [-1])
