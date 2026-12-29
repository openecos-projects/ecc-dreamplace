from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from dreamplace.macroPlaceDB import MacroPlaceDB
from dreamplace.ops.placeio_eccdb.place_io import ColumnarPlaceTable

TIMING_ARC_TABLES = (
    "flat_inst_arcs_by_level",
    "endpoints_constraint_arcs",
    "endpoints_timing_check_arcs",
)


@pytest.fixture
def native_table():
    geometry = SimpleNamespace(
        node_names=["std", "macro"],
        pin_names=["std/A", "macro/A", "std/B"],
        net_names=["clk", "data"],
        node_orient=[b"N", b"N"],
        pin_direct=["I", "O", "O"],
        num_nodes=2,
        num_terminals=0,
        num_terminal_NIs=0,
        num_movable_pins=3,
        node_x=[4, 12],
        node_y=[8, 16],
        node_size_x=[4, 8],
        node_size_y=[4, 8],
        node_is_hard_macro=[0, 1],
        macro_writeback_candidate=[0, 1],
        node2orig_node_map=[0, 1],
        pin_offset_x=[1, 2, 1],
        pin_offset_y=[1, 2, 1],
        clock_net_names=["clk"],
        net_weights=[2, 3],
        flat_net2pin_map=[0, 1, 2],
        flat_net2pin_start_map=[0, 2, 3],
        flat_node2pin_map=[0, 2, 1],
        flat_node2pin_start_map=[0, 2, 3],
        pin2node_map=[0, 1, 0],
        pin2net_map=[0, 0, 1],
        rows=[[2, 4, 42, 44]],
        flat_region_boxes=[[6, 8, 26, 28]],
        flat_region_boxes_start=[0, 1],
        node2fence_region_map=[0, 0],
        xl=2,
        yl=4,
        xh=42,
        yh=44,
        row_height=4,
        site_width=2,
        total_fixed_node_area=0,
        total_space_area=1600,
        dbu=1000,
        routing_grid_xl=2,
        routing_grid_yl=4,
        routing_grid_xh=42,
        routing_grid_yh=44,
        num_routing_grids_x=1,
        num_routing_grids_y=1,
        unit_horizontal_capacities=[2],
        unit_vertical_capacities=[3],
        min_wire_widths=[2],
        min_wire_spacings=[4],
        initial_horizontal_demand_map=[0],
        initial_vertical_demand_map=[0],
        m2_pg_rail_density_boxes=[[2, 4, 42, 6]],
    )
    timing = SimpleNamespace(
        clock_pins=[0],
        clk_pin_names=["std/A"],
        start_points=[],
        end_points=[],
        FF_ids=[],
        clk_pin_r_aat=[0],
        clk_pin_f_aat=[0],
        clk_pin_rtran=[0],
        clk_pin_ftran=[0],
        net2driver_pin_map=[1, 2],
        net_flat_arcs_start=[0, 1, 1],
        net_flat_arcs=[[1, 0]],
        inst_flat_arcs_start=[0, 0, 0],
        inst_flat_arcs=[],
        inrdelays=[],
        infdelays=[],
        inrtrans=[],
        inftrans=[],
        outcaps=[],
        endpoints_rRAT=[],
        endpoints_fRAT=[],
        endpoints_constraint_arcs=[],
        main_id_2_cell_id_start=[0, 1],
        cell_id_2_arc_id_start=[0, 1],
        inst_main_id=[0, -1],
        inst_libcell_offset=[0, -1],
        main_id_is_sizeable=[0],
        flat_libcell_names=["BUF_X1"],
        flat_libcell_info_indices=np.array([[0, 1, 0]]),
        flat_libcell_family_names=["BUF"],
        flat_libcell_family_limits=np.array([[1, 1]]),
        flat_libarc_source_ports=["A"],
        flat_libarc_sink_ports=["Y"],
        flat_libarc_info_indices=np.array([[0, 0, 1, 1]]),
        cell_id_2_libpin_id_start=[0, 2],
        flat_lib_pin_names=["A", "Y"],
        pin_2_libpin_offset=[0, -1, 1],
        flat_libcell_width=[4],
        flat_libcell_height=[4],
        flat_libcell_leakage=[0],
        flat_lib_pin_offset_x=[1, 3],
        flat_lib_pin_offset_y=[1, 1],
        flat_lib_pin_cap=[0, 0],
        flat_lib_pin_rcap=[0, 0],
        flat_lib_pin_fcap=[0, 0],
        flat_lib_pin_cap_limit=[0, 0],
        flat_lib_pin_slew_limit=[0, 0],
        r_unit=1,
        c_unit=1,
    )
    for arc in ("f_delay", "r_delay", "f_trans", "r_trans", "f_check", "r_check"):
        for field in ("values", "trans_table", "cap_table"):
            setattr(timing, f"{arc}_flat_luts_{field}", [[0]])
        setattr(timing, f"{arc}_flat_luts_dim", [[1, 1]])

    for columns in (geometry, timing):
        for name, values in vars(columns).items():
            if not isinstance(values, (np.ndarray, list)) or (
                len(values) and isinstance(values[0], (str, bytes))
            ):
                continue
            values = np.asarray(
                values,
                dtype=np.int32
                if ("map" in name or name == "flat_region_boxes_start")
                else np.float32,
            )
            values.setflags(write=False)
            setattr(columns, name, values)

    for name in TIMING_ARC_TABLES:
        rows = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
        rows.setflags(write=False)
        setattr(timing, name, rows)

    return ColumnarPlaceTable(geometry, timing, backend=None)


def test_columnar_name_maps_are_lazy_and_cached(native_table):
    expected = {
        "node_name2id_map": {"std": 0, "macro": 1},
        "pin_name2id_map": {"std/A": 0, "macro/A": 1, "std/B": 2},
        "net_name2id_map": {"clk": 0, "data": 1},
    }
    for name, mapping in expected.items():
        assert name not in vars(native_table)
        cached = getattr(native_table, name)
        assert cached == mapping
        assert getattr(native_table, name) is cached


@pytest.mark.parametrize(
    "name, expected",
    [
        ("node2pin_map", [[0, 2], [1]]),
        ("net2pin_map", [[0, 1], [2]]),
    ],
)
def test_columnar_rows_are_cached_and_read_only(native_table, name, expected):
    rows = getattr(native_table, name)

    assert getattr(native_table, name) is rows
    assert not rows.flags.writeable
    assert all(not row.flags.writeable for row in rows)
    assert [row.tolist() for row in rows] == expected


@pytest.mark.parametrize("region_count", [0, 1, 2])
def test_columnar_regions_are_cached_immutable_and_have_sequence_truthiness(region_count):
    boxes = np.array([[6, 8, 26, 28], [28, 30, 34, 36]])[:region_count]
    boxes.setflags(write=False)
    geometry = SimpleNamespace(
        flat_region_boxes=boxes, flat_region_boxes_start=np.arange(region_count + 1),
    )
    table = ColumnarPlaceTable(geometry, timing=None, backend=None)

    regions = table.regions

    assert table.regions is regions
    assert isinstance(regions, tuple)
    assert bool(regions) is bool(region_count)
    assert all(not region.flags.writeable for region in regions)
    assert [region.tolist() for region in regions] == [[box] for box in boxes.tolist()]


def test_placedb_defers_pin_names_and_owns_pin_rows(native_table):
    params = SimpleNamespace(place_io_engine="eccdb", with_sta=False, max_net_weight="inf")
    placedb = MacroPlaceDB(None)
    placedb.dtype = np.float32
    assert placedb.pin_name2id_map == {}

    placedb.initialize_from_rawdb(native_table, params)

    assert "pin_name2id_map" not in vars(native_table)
    assert placedb.node_name2id_map == native_table.node_name2id_map
    assert placedb.node_name2id_map is not native_table.node_name2id_map
    snapshots = {}
    for name in ("node2pin_map", "net2pin_map"):
        assert name not in vars(native_table)
        native_rows = getattr(native_table, name)
        native_flat = getattr(native_table, f"flat_{name}")
        placedb_rows = getattr(placedb, name)
        placedb_flat = getattr(placedb, f"flat_{name}")
        snapshots[name] = (native_rows, [row.tolist() for row in native_rows], native_flat.copy())
        assert placedb_rows.flags.writeable
        for row, native_row in zip(placedb_rows, native_rows, strict=True):
            np.testing.assert_array_equal(row, native_row)
            assert row.ndim == 1
            assert row.dtype == np.int32
            assert row.flags.writeable
            assert row.base is placedb_rows[0].base
            assert not np.shares_memory(row, native_flat)
            assert not np.shares_memory(row, placedb_flat)

    placedb.sort()

    assert [row.tolist() for row in placedb.node2pin_map] == [[1, 0], [2]]
    assert [row.tolist() for row in placedb.net2pin_map] == [[0], [1, 2]]
    assert native_table.net_name2id_map == {"clk": 0, "data": 1}
    for name, (native_rows, original_rows, original_flat) in snapshots.items():
        assert getattr(native_table, name) is native_rows
        assert [row.tolist() for row in native_rows] == original_rows
        np.testing.assert_array_equal(getattr(native_table, f"flat_{name}"), original_flat)
        np.testing.assert_array_equal(getattr(placedb, f"flat_{name}"), original_flat)

    assert "pin_name2id_map" not in vars(native_table)
    pin_map = placedb.pin_name2id_map
    assert pin_map == {"std/A": 0, "macro/A": 1, "std/B": 2}
    assert placedb.pin_name2id_map is native_table.pin_name2id_map is pin_map


def test_placedb_decodes_mixed_columnar_node_names(native_table):
    native_table.geometry.node_names = ["std", b"macro"]
    params = SimpleNamespace(place_io_engine="eccdb", with_sta=False, max_net_weight="inf")
    placedb = MacroPlaceDB(None)
    placedb.dtype = np.float32

    placedb.initialize_from_rawdb(native_table, params)

    assert placedb.node_name2id_map == {"std": 0, "macro": 1}


def test_placedb_pin_name_map_assignment_overrides_deferred_lookup(native_table):
    params = SimpleNamespace(place_io_engine="eccdb", with_sta=False, max_net_weight="inf")
    placedb = MacroPlaceDB(None)
    placedb.dtype = np.float32
    placedb.initialize_from_rawdb(native_table, params)

    replacement = {"other/A": 0}
    placedb.pin_name2id_map = replacement

    assert placedb.pin_name2id_map is replacement
    assert "pin_name2id_map" not in vars(native_table)


@pytest.mark.parametrize("name", TIMING_ARC_TABLES)
def test_placedb_owns_writable_timing_arc_rows(native_table, name):
    params = SimpleNamespace(place_io_engine="eccdb", with_sta=True, max_net_weight="inf")
    placedb = MacroPlaceDB(None)
    placedb.dtype = np.float32
    source = getattr(native_table, name)
    original = source.copy()
    assert not source.flags.writeable

    placedb.initialize_from_rawdb(native_table, params)

    rows = getattr(placedb, name)
    np.testing.assert_array_equal(rows, original)
    rows[0, -1] = 42
    assert rows.flags.writeable
    assert rows[0, -1] == 42
    np.testing.assert_array_equal(source, original)


def test_placedb_owns_mutable_columns_from_read_only_native_table(native_table, monkeypatch):
    params = SimpleNamespace(
        place_io_engine="eccdb",
        with_sta=True,
        max_net_weight="inf",
        zero_clock_net_weight_flag=True,
        shift_factor=[2, 4],
        scale_factor=0.5,
        cell_padding_x=1,
        macro_only=True,
        bndry_padding_x=0,
        bndry_padding_y=0,
        macro_halo_x=1,
        macro_halo_y=2,
        macro_pin_halo_x=0,
        macro_pin_halo_y=0,
    )
    placedb = MacroPlaceDB(None)
    placedb.dtype = np.float32
    placedb.movable_slice = slice(0, 2)
    placedb.fixed_slice = slice(2, 2)
    placedb.routing_H = placedb.routing_V = 1
    placedb.macro_util_H = placedb.macro_util_V = np.empty(0)
    writeback = Mock()
    monkeypatch.setattr(placedb, "write_placement_back", writeback)
    snapshots = {
        name: values.copy()
        for columns in (native_table.geometry, native_table.timing)
        for name, values in vars(columns).items()
        if isinstance(values, np.ndarray)
    }

    placedb.initialize_from_rawdb(native_table, params)

    np.testing.assert_array_equal(placedb.net2driver_pin_map, [-1, 2])
    np.testing.assert_array_equal(placedb.net_flat_arcs_start, [0, 0, 0])
    np.testing.assert_array_equal(placedb.net_weights, [0, 3])
    placedb.set_net_weights()
    placedb.scale(params.shift_factor, params.scale_factor)
    np.testing.assert_array_equal(placedb.rows, [[0, 0, 20, 20]])
    np.testing.assert_array_equal(placedb.regions[0], [[2, 2, 12, 12]])
    np.testing.assert_array_equal(placedb.flat_region_boxes, placedb.regions[0])
    np.testing.assert_array_equal(placedb.min_wire_widths, [1])
    np.testing.assert_array_equal(placedb.min_wire_spacings, [2])
    np.testing.assert_array_equal(placedb.flat_libcell_width, [2])
    np.testing.assert_array_equal(placedb.flat_libcell_height, [2])
    np.testing.assert_array_equal(placedb.flat_lib_pin_offset_x, [0.5, 1.5])
    np.testing.assert_array_equal(placedb.flat_lib_pin_offset_y, [0.5, 0.5])

    placedb.update_macros(params)
    placedb.pin_density_inflation(0.01)
    placedb._apply_cell_padding(params)
    np.testing.assert_array_equal(placedb.node_size_x, [7, 8])
    placedb.apply(params, [3, 6], [4, 7])
    node_x, node_y = writeback.call_args.args
    np.testing.assert_array_equal(node_x, [8, 14])
    np.testing.assert_array_equal(node_y, [12, 18])
    placedb.sort()
    np.testing.assert_array_equal(placedb.pin2net_map, [0, 1, 1])
    np.testing.assert_array_equal(placedb.node2pin_map[0], [1, 0])
    assert native_table.net_name2id_map == {"clk": 0, "data": 1}

    for name, original in snapshots.items():
        np.testing.assert_array_equal(getattr(native_table, name), original, err_msg=name)
