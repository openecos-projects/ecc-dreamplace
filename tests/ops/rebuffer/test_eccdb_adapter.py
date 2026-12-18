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
