import ctypes
import gzip
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from dreamplace.BasicPlace import PlaceDataCollection
from dreamplace.macroPlaceDB import MacroPlaceDB
from dreamplace.NonLinearPlace import NonLinearPlace
from dreamplace.ops.buffer_insertion.buffering_state_builder import _metadata
from dreamplace.ops.placeio_common.backend_contract import ecc_backend_caps
from dreamplace.ops.placeio_eccdb import place_io
from dreamplace.ops.placeio_eccdb.place_io import (
    ColumnarPlaceTable,
    EccdbPlaceIOBackend,
    PlaceIOFunction,
)
from dreamplace.ops.placeio_eccdb.timing_generation import TimingGenerationLease


class Database:
    pass


def test_write_def_delegates_plain_def_directly(monkeypatch, tmp_path):
    path = tmp_path / "out.def"
    database = Database()
    database.write_def = Mock()
    create_scratch = Mock()
    gzip_open = Mock()
    monkeypatch.setattr(place_io, "TemporaryDirectory", create_scratch)
    monkeypatch.setattr(place_io.gzip, "open", gzip_open)

    assert place_io.write_def(database, path) is True

    database.write_def.assert_called_once_with(str(path))
    create_scratch.assert_not_called()
    gzip_open.assert_not_called()


@pytest.mark.parametrize("filename", ["out.def.gz", "out.def.GZ"])
def test_write_def_native_gzip_replaces_regular_file(monkeypatch, tmp_path, filename):
    path = tmp_path / filename
    previous = gzip.compress(b"previous DEF\n")
    path.write_bytes(previous)
    compressed = gzip.compress(b"VERSION 5.8 ;\nEND DESIGN\n")
    database = Database()
    database.write_def = Mock(side_effect=lambda output: Path(output).write_bytes(compressed))
    gzip_open = Mock()
    replace_file = Mock(wraps=Path.replace)

    def replace_compressed(source, destination):
        assert destination.read_bytes() == previous
        assert source.read_bytes() == compressed
        return replace_file(source, destination)

    monkeypatch.setattr(sys.modules[__name__], "NATIVE_DEF_GZIP", True, raising=False)
    monkeypatch.setattr(place_io.gzip, "open", gzip_open)
    monkeypatch.setattr(Path, "replace", replace_compressed)

    assert place_io.write_def(database, path) is True

    database.write_def.assert_called_once()
    staged = Path(database.write_def.call_args.args[0])
    assert staged.name == path.name
    assert staged.parent.parent == path.parent
    replace_file.assert_called_once_with(staged, path)
    gzip_open.assert_not_called()
    assert path.read_bytes() == compressed
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("filename", ["out.def.gz", "out.def.GZ"])
def test_write_def_native_gzip_replaces_symlink(monkeypatch, tmp_path, filename):
    path = tmp_path / filename
    target = tmp_path / "target.def.gz"
    previous = gzip.compress(b"previous DEF\n")
    target.write_bytes(previous)
    path.symlink_to(target.name)
    contents = b"VERSION 5.8 ;\nEND DESIGN\n"
    compressed = gzip.compress(contents)
    database = Database()
    database.write_def = Mock(side_effect=lambda output: Path(output).write_bytes(compressed))
    gzip_open = Mock()
    monkeypatch.setattr(sys.modules[__name__], "NATIVE_DEF_GZIP", True, raising=False)
    monkeypatch.setattr(place_io.gzip, "open", gzip_open)

    assert place_io.write_def(database, path) is True

    database.write_def.assert_called_once()
    staged = Path(database.write_def.call_args.args[0])
    assert staged.name == path.name
    assert staged.parent.parent == path.parent
    gzip_open.assert_not_called()
    assert not path.is_symlink()
    assert path.is_file()
    assert gzip.decompress(path.read_bytes()) == contents
    assert target.read_bytes() == previous
    assert set(tmp_path.iterdir()) == {path, target}


def test_write_def_native_gzip_replaces_fifo(monkeypatch, tmp_path):
    path = tmp_path / "out.def.gz"
    os.mkfifo(path)
    compressed = gzip.compress(b"VERSION 5.8 ;\nEND DESIGN\n")
    database = Database()
    replace_file = Path.replace

    def write_staged(output):
        staged = Path(output)
        # Fail before attempting a write that would block on the FIFO.
        assert staged != path
        staged.write_bytes(compressed)

    def replace_fifo(source, destination):
        assert destination == path
        assert destination.is_fifo()
        return replace_file(source, destination)

    database.write_def = Mock(side_effect=write_staged)
    monkeypatch.setattr(sys.modules[__name__], "NATIVE_DEF_GZIP", True, raising=False)
    monkeypatch.setattr(Path, "replace", replace_fifo)

    assert place_io.write_def(database, path) is True

    assert path.is_file()
    assert path.read_bytes() == compressed
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("filename", ["out.def.gz", "out.def.GZ"])
def test_write_def_native_gzip_failure_preserves_symlink(monkeypatch, tmp_path, filename):
    path = tmp_path / filename
    target = tmp_path / "target.def.gz"
    previous = gzip.compress(b"previous DEF\n")
    target.write_bytes(previous)
    path.symlink_to(target.name)
    database = Database()

    def fail_write(output):
        Path(output).write_bytes(b"partial output")
        raise RuntimeError("native DEF write failed")

    database.write_def = Mock(side_effect=fail_write)
    monkeypatch.setattr(sys.modules[__name__], "NATIVE_DEF_GZIP", True, raising=False)

    with pytest.raises(RuntimeError, match="native DEF write failed"):
        place_io.write_def(database, path)

    assert path.is_symlink()
    assert path.readlink() == Path(target.name)
    assert target.read_bytes() == previous
    assert set(tmp_path.iterdir()) == {path, target}


@pytest.mark.parametrize("filename", ["out.def.gz", "out.def.GZ"])
@pytest.mark.parametrize("native_def_gzip", [None, False], ids=["missing", "disabled"])
def test_write_def_gzip_fallback_replaces_destination(
    monkeypatch, tmp_path, filename, native_def_gzip
):
    if native_def_gzip is None:
        monkeypatch.delattr(sys.modules[__name__], "NATIVE_DEF_GZIP", raising=False)
    else:
        monkeypatch.setattr(sys.modules[__name__], "NATIVE_DEF_GZIP", False, raising=False)

    path = tmp_path / filename
    previous = gzip.compress(b"previous DEF\n")
    path.write_bytes(previous)
    contents = b"VERSION 5.8 ;\nEND DESIGN\n"
    database = Database()
    database.write_def = Mock(side_effect=lambda output: Path(output).write_bytes(contents))
    replace_file = Mock(wraps=Path.replace)

    def replace_compressed(source, destination):
        assert destination.read_bytes() == previous
        assert gzip.decompress(source.read_bytes()) == contents
        return replace_file(source, destination)

    monkeypatch.setattr(Path, "replace", replace_compressed)

    assert place_io.write_def(database, path) is True

    database.write_def.assert_called_once()
    plain = Path(database.write_def.call_args.args[0])
    assert plain.name == "out.def"
    assert plain.parent.parent == path.parent
    replace_file.assert_called_once_with(plain.with_name(path.name), path)
    assert gzip.decompress(path.read_bytes()) == contents
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("with_sta", [False, True, "0", "1"])
@pytest.mark.parametrize("repair", [0, 1])
@pytest.mark.parametrize("midplace", ["off", "on"])
def test_node_pin_order_follows_timing_carrier(monkeypatch, with_sta, repair, midplace):
    session = Mock()
    session.refresh_timing.return_value = SimpleNamespace(
        timing_parasitics_initialization="none", timing_preparation_mode="complete"
    )
    factory = Mock(return_value=session)
    monkeypatch.setattr(sys.modules[__name__], "PlaceSession", factory, raising=False)
    monkeypatch.setattr("dreamplace.ops.placeio_eccdb.timing_schema.validate_timing_schema", lambda table: None)
    params = SimpleNamespace(
        with_sta=with_sta,
        repair_buffering_enable=repair,
        repair_buffering_midplace_enable=midplace,
    )
    EccdbPlaceIOBackend(Database(), params)
    assert factory.call_args.args[1]["rebuild_timing_carrier"] is (
        with_sta in (True, "1") and (repair == 1 or midplace == "on")
    )


def test_repair_library_source_survives_timing_refresh(monkeypatch):
    geometry = SimpleNamespace(node_names=[], pin_names=[], net_names=[])
    session = Mock(physical_table=Mock(return_value=geometry))
    session.refresh_timing.side_effect = lambda mode: SimpleNamespace(timing_parasitics_initialization="none")
    factory = Mock(return_value=session)
    monkeypatch.setattr(sys.modules[__name__], "PlaceSession", factory, raising=False)
    monkeypatch.setattr("dreamplace.ops.placeio_eccdb.timing_schema.validate_timing_schema", lambda table: None)
    params = SimpleNamespace(
        with_sta=True,
        design_inputs={"lib": Path("slow.lib")},
        lef_input=["tech.lef", "cells.lef"],
        gpugr_bottom_routing_layer="M3",
    )
    backend = EccdbPlaceIOBackend(Database(), params)
    source = backend.pydb.repair_library_source
    assert (source.liberties, source.lefs) == (("slow.lib",), ("tech.lef", "cells.lef"))
    assert factory.call_args.args[1]["signal_rc_layer"] == "M3"
    assert backend.read_tables("incremental_sizing").repair_library_source is source


@pytest.mark.parametrize(
    "inputs, expected_libs, expected_hierarchy",
    [
        ({"verilog": Path("design.v")}, [], "design.v"),
        ({"lib": None, "hierarchy_verilog": "hier.v", "verilog": "flat.v"}, [], "hier.v"),
        (
            {"lib": "corner.lib", "hierarchy_verilog": "", "verilog": "design.v"},
            ["corner.lib"],
            "design.v",
        ),
        ({"lib": Path("corner.lib")}, ["corner.lib"], ""),
        ({"lib": [Path("slow.lib"), "fast.lib"]}, ["slow.lib", "fast.lib"], ""),
    ],
)
def test_place_session_options(monkeypatch, inputs, expected_libs, expected_hierarchy):
    geometry = SimpleNamespace(node_names=[], pin_names=[], net_names=[])
    session_factory = Mock(return_value=Mock(physical_table=Mock(return_value=geometry)))
    monkeypatch.setattr(sys.modules[__name__], "PlaceSession", session_factory, raising=False)
    database = Database()

    backend = EccdbPlaceIOBackend(database, SimpleNamespace(design_inputs=inputs))

    session_database, options = session_factory.call_args.args
    assert session_database is database
    assert (options["liberty_paths"], options["hierarchy_verilog"]) == (
        expected_libs,
        expected_hierarchy,
    )
    assert backend.pydb.geometry is geometry
    backend.session.refresh_timing.assert_not_called()


@pytest.mark.parametrize("starts", [[], [0]])
def test_csr_rows_without_rows(starts):
    rows = ColumnarPlaceTable._csr_rows(np.empty(0, dtype=np.int32), starts)

    assert rows.shape == (0,)
    assert rows.dtype == object


def test_writable_pin_maps_are_isolated_from_flat_buffers_and_cached_rows():
    geometry = SimpleNamespace(
        flat_node2pin_map=np.array([0, 2, 1], dtype=np.int32),
        flat_node2pin_start_map=np.array([0, 2, 3], dtype=np.int32),
        flat_net2pin_map=np.array([0, 1, 2], dtype=np.int32),
        flat_net2pin_start_map=np.array([0, 1, 3], dtype=np.int32),
    )
    geometry.flat_node2pin_map.setflags(write=False)
    geometry.flat_net2pin_map.setflags(write=False)
    table = ColumnarPlaceTable(geometry, timing=None, backend=None)
    cached_node_rows, cached_net_rows = table.node2pin_map, table.net2pin_map

    node_rows, net_rows = table.writable_pin_maps()

    for rows, cached_rows, flat in (
        (node_rows, cached_node_rows, table.flat_node2pin_map),
        (net_rows, cached_net_rows, table.flat_net2pin_map),
    ):
        original_rows = [row.tolist() for row in cached_rows]
        original_flat = flat.copy()
        assert rows.flags.writeable
        assert [row.tolist() for row in rows] == original_rows
        for row in rows:
            row[:] = -1
        assert [row.tolist() for row in cached_rows] == original_rows
        np.testing.assert_array_equal(flat, original_flat)


@pytest.mark.parametrize(
    "engine, expected",
    [("eccdb", True), ("ecc", True), ("openroad", True), ("ieda", False)],
)
def test_openroad_backed_aimp_db_engines(engine, expected):
    placer = NonLinearPlace.__new__(NonLinearPlace)

    assert (
        placer._openroad_backed_aimp_db_enabled(SimpleNamespace(place_io_engine=engine)) is expected
    )


def test_buffering_metadata_keeps_callable_placedb_with_no_pydb():
    placedb = MacroPlaceDB(None)
    placedb.dbu = 1000
    data = PlaceDataCollection.__new__(PlaceDataCollection)
    data._initialize_buffering_database_handles(placedb)

    assert placedb.pydb is None
    assert _metadata(data, None) is placedb
    assert (
        _metadata(SimpleNamespace(buffering_metadata=placedb.buffering_metadata), None) is placedb
    )
    assert _metadata(SimpleNamespace(buffering_metadata=lambda: placedb), None) is placedb


@pytest.fixture
def timing_backend():
    backend = EccdbPlaceIOBackend.__new__(EccdbPlaceIOBackend)
    backend.timing_enabled = True
    backend.refresh_generation = 7
    backend.pydb = object()
    backend.sparse_timing_view = object()
    backend.backend_caps = replace(
        ecc_backend_caps(timing=True, backend="eccdb"),
        supports_apply_sizing=True,
        supports_buffer_commit=True,
        supports_committed_refresh=True,
    )
    backend.read_tables = Mock()
    return backend


@pytest.mark.parametrize("chunk_size", [1, 2])
@pytest.mark.parametrize(
    "current_cell_ids",
    [
        pytest.param([None, 10], id="list"),
        pytest.param(np.array([None, 10], dtype=object), id="object-array"),
        pytest.param(np.ma.array([0, 10], mask=[True, False]), id="masked-array"),
    ],
)
def test_sizing_skips_current_ids_for_nodes_without_a_family(
    timing_backend, monkeypatch, chunk_size, current_cell_ids,
):
    monkeypatch.setattr(place_io, "_SIZING_CHUNK_SIZE", chunk_size)
    monkeypatch.delenv("ECC_REPLAY_CAPTURE_DIR", raising=False)
    timing_backend.pydb = SimpleNamespace(
        inst_main_id=[-1, 0],
        main_id_2_cell_id_start=[0, 12],
        apply_sizing=Mock(return_value={"ok": True, "accepted_count": 1, "rejected_count": 0}),
    )
    cell_master_names = [f"BUF_X{drive}" for drive in range(1, 13)]

    summary = PlaceIOFunction.apply_sizing(
        timing_backend, [-1, 11], cell_master_names, current_cell_ids=current_cell_ids,
    )

    timing_backend.pydb.apply_sizing.assert_called_once_with([1], ["BUF_X12"])
    assert summary == {"ok": True, "accepted_count": 1, "rejected_count": 0, "requested_count": 1}


def test_sizing_rejects_masked_current_id_for_node_with_family(timing_backend):
    pydb = timing_backend.pydb = SimpleNamespace(
        inst_main_id=[-1, 0],
        main_id_2_cell_id_start=[0, 2],
        apply_sizing=Mock(),
    )
    current_cell_ids = np.ma.array([0, 0], mask=[False, True])

    with pytest.raises(ValueError, match="^current_cell_ids must not contain masked values$"):
        PlaceIOFunction.apply_sizing(
            timing_backend, [-1, 1], ["BUF_X1", "BUF_X2"], current_cell_ids=current_cell_ids,
        )

    pydb.apply_sizing.assert_not_called()


def test_refresh_rejects_disabled_timing_before_reading_tables(timing_backend):
    timing_backend.timing_enabled = False
    original_table = timing_backend.pydb

    with pytest.raises(RuntimeError, match="requires a timing-enabled backend"):
        PlaceIOFunction.refresh(timing_backend)

    timing_backend.read_tables.assert_not_called()
    assert timing_backend.refresh_generation == 7
    assert timing_backend.pydb is original_table


@pytest.mark.parametrize("failure", [RuntimeError("native refresh failed"), None])
def test_refresh_invalidates_timing_on_failure(timing_backend, failure):
    old_lease = TimingGenerationLease(timing_backend, id(timing_backend.pydb), 7)
    timing_backend.read_tables.side_effect = failure
    timing_backend.read_tables.return_value = SimpleNamespace(timing_refresh_mode="full_rebuild")

    if failure is not None:
        with pytest.raises(RuntimeError, match="native refresh failed"):
            PlaceIOFunction.refresh(timing_backend)
    else:
        with pytest.raises(AttributeError, match="timing_schema_version"):
            PlaceIOFunction.refresh(timing_backend)

    assert not timing_backend.timing_enabled
    assert timing_backend.pydb is None
    assert timing_backend.sparse_timing_view is None
    assert timing_backend.refresh_generation == 7
    assert (
        PlaceIOFunction.backend_caps(timing_backend) == ecc_backend_caps(backend="eccdb").to_dict()
    )
    with pytest.raises(RuntimeError, match="invalid or replaced native generation"):
        old_lease.require_current()


def test_refresh_reports_new_generation(timing_backend):
    table = SimpleNamespace(timing_refresh_mode="full_rebuild", timing_schema_version=3)
    timing_backend.read_tables.return_value = table

    refreshed, summary = PlaceIOFunction.refresh(timing_backend, refresh_mode="incremental_sizing")

    timing_backend.read_tables.assert_called_once_with("incremental_sizing")
    assert refreshed is table
    assert timing_backend.refresh_generation == 8
    assert summary == {
        "status": "ok",
        "requested_refresh_mode": "incremental_sizing",
        "effective_refresh_mode": "full_rebuild",
        "requested_rebuild_mode": "full_rebuild",
        "refresh_generation": 8,
        "timing_schema_version": 3,
    }


def test_position_refresh_keeps_timing_pin_ids_after_resize():
    original = SimpleNamespace(
        node_names=["src", "sink"], net_names=["n"], pin_names=["src:Y", "sink:A"],
        pin2node_map=np.array([0, 1]), pin2net_map=np.array([0, 0]),
        flat_node2pin_map=np.array([0, 1]), flat_node2pin_start_map=np.array([0, 1, 2]),
        pin_offset_x=np.array([1, 2]), pin_offset_y=np.array([3, 4]),
    )
    table = ColumnarPlaceTable(original, SimpleNamespace(net2driver_pin_map=np.array([0])), None)
    ids = table.pin_name2id_map
    rows = table.node2pin_map
    updated = SimpleNamespace(
        node_names=["src", "sink"], net_names=["n"], pin_names=["sink:A", "src:Y"],
        node_master_names=["X2", "X1"],
        pin2node_map=np.array([1, 0]), pin2net_map=np.array([0, 0]),
        pin_offset_x=np.array([10, 20]), pin_offset_y=np.array([30, 40]), pin_direct=["FS", "N"],
        node_x=np.array([4, 6]), node_y=np.array([0, 2]), node_orient=["N", "FS"],
        node_size_x=np.array([3, 2]), node_size_y=np.array([2, 2]),
    )
    table.refresh_positions(updated)
    assert table.pin_name2id_map is ids and table.node2pin_map is rows
    assert table.pin_names[table.net2driver_pin_map[0]] == "src:Y"
    assert table.node_x is updated.node_x
    assert table.node_master_names == ["X2", "X1"]
    assert table.pin_direct == ["N", "FS"]
    np.testing.assert_array_equal(table.pin_offset_x, [20, 10])
    np.testing.assert_array_equal(table.pin_offset_y, [40, 30])
    assert not table.pin_offset_x.flags.writeable and not table.pin_offset_y.flags.writeable
    assert original.pin_offset_x.tolist() == [1, 2]
    for key, value in [
        ("net_names", ["changed"]), ("pin_names", ["src:Y", "src:Y"]),
        ("pin_names", ["unknown", "src:Y"]), ("pin2node_map", np.array([0, 1])),
        ("pin2net_map", np.array([1, 0])),
    ]:
        invalid = SimpleNamespace(**{**vars(updated), key: value})
        with pytest.raises(RuntimeError, match="topology changed"):
            table.refresh_positions(invalid)
        assert table.pin_offset_x.tolist() == [20, 10]

    reconnected = SimpleNamespace(**{**vars(original), "pin2net_map": np.array([0, 1])})
    with pytest.raises(RuntimeError, match="topology changed"):
        table.refresh_positions(reconnected)


def test_libarc_rows_support_indexing_and_row_slices():
    timing = SimpleNamespace(
        flat_libarc_source_ports=["A", "B", "C"], flat_libarc_sink_ports=["Y"] * 3,
        flat_libarc_info_indices=np.array([[1, 2], [3, 4], [5, 6]]),
    )
    rows = ColumnarPlaceTable(None, timing, None).flat_libarc_info
    assert rows[1] == ("B", "Y", 3, 4)
    assert list(rows[1:]) == list(rows)[1:]


@pytest.mark.parametrize(
    "inputs, hold, eligible",
    [
        ({}, False, True),
        ({"timing_mode": "model_only"}, False, True),
        ({"timing_mode": "complete"}, False, False),
        ({"timing_model_only": False}, False, False),
        ({"timing_model_only": "false"}, False, False),
        ({"timing_model_only": "0"}, False, False),
        ({"timing_model_only": None}, False, True),
        ({"spef_path": "design.spef"}, False, False),
        ({}, True, False),
    ],
)
def test_setup_remap_uses_resolved_clock_mode(monkeypatch, inputs, hold, eligible):
    timing = SimpleNamespace(has_propagated_clock=0, timing_parasitics_initialization="none", timing_preparation_mode="model_only")
    session = Mock()
    session.refresh_timing.return_value = timing
    factory = Mock(return_value=session)
    monkeypatch.setattr(sys.modules[__name__], "PlaceSession", factory, raising=False)
    monkeypatch.setattr("dreamplace.ops.placeio_eccdb.timing_schema.validate_timing_schema", lambda table: object())
    monkeypatch.setattr("dreamplace.ops.placeio_eccdb.hold_schema.read_hold_timing_schema", lambda table: None)
    capture = Mock()
    monkeypatch.setattr(place_io.SetupReference, "capture", capture)
    params = SimpleNamespace(
        with_sta=True, repair_buffering_enable=True, timing_hold_enabled=hold, design_inputs=inputs
    )
    backend = EccdbPlaceIOBackend(Database(), params)
    assert factory.call_args.args[1]["timing_model_only"] is False
    assert factory.call_args.args[1]["ideal_clock_model_only"] is eligible
    assert capture.called == eligible
    backend.read_tables("incremental_sizing")
    assert capture.return_value.remap.call_count == int(eligible)
    timing.timing_preparation_mode = "complete"
    backend.read_tables("full_rebuild")
    assert backend._setup_reference is None
    assert capture.return_value.remap.call_count == int(eligible)
    timing.timing_preparation_mode = "model_only"
    timing.has_propagated_clock = 1
    backend.read_tables("full_rebuild")
    assert backend._setup_reference is None
    assert capture.return_value.remap.call_count == int(eligible)


@pytest.mark.parametrize(
    "sta, repair, rc, hold, spef, publish",
    [
        (True, True, "placement", False, "", True),
        (True, False, "gr", False, "", True),
        (True, False, "placement", False, "", False),
        (False, True, "gr", False, "", False),
        (True, True, "gr", True, "", False),
        (True, True, "gr", False, "routed.spef", False),
    ],
)
def test_publish_pin_order_is_independent_of_timing_carrier(monkeypatch, sta, repair, rc, hold, spef, publish):
    session = Mock()
    session.refresh_timing.return_value = SimpleNamespace(
        timing_parasitics_initialization="none", timing_preparation_mode="complete"
    )
    factory = Mock(return_value=session)
    monkeypatch.setattr(sys.modules[__name__], "PlaceSession", factory, raising=False)
    monkeypatch.setattr("dreamplace.ops.placeio_eccdb.timing_schema.validate_timing_schema", lambda table: None)
    monkeypatch.setattr("dreamplace.ops.placeio_eccdb.hold_schema.read_hold_timing_schema", lambda table: None)
    params = SimpleNamespace(
        with_sta=sta,
        timing_hold_enabled=hold,
        timing_rc_mode=rc,
        repair_buffering_enable=repair,
        design_inputs={"spef": spef},
    )
    EccdbPlaceIOBackend(Database(), params)
    options = factory.call_args.args[1]
    assert options["publish_pin_order"] is publish
    assert options["rebuild_timing_carrier"] is (sta and repair)


def test_columnar_rows_are_python_sequences():
    timing = SimpleNamespace(
        flat_libcell_names=["X1", "X2"],
        flat_libcell_info_indices=np.array([[0, 1], [0, 2]]),
        hold_launch_columns={"pin": [2, 3], "clock": [1, 0]},
    )
    table = ColumnarPlaceTable(None, timing, None)
    check = ctypes.pythonapi.PySequence_Check
    check.argtypes = [ctypes.py_object]
    check.restype = ctypes.c_int
    for rows in (table.flat_libcell_info, table.hold_launches):
        assert check(rows) == 1
        assert rows[np.int64(-1)] == list(rows)[-1]
        assert type(rows[::-1]) is type(rows)
        assert list(rows[::-1]) == list(rows)[::-1]
        assert rows[1:][0] == rows[1]
        with pytest.raises(IndexError):
            _ = rows[2]
        with pytest.raises(TypeError):
            _ = rows[0.5]
    assert table.hold_launches[0] == {"pin": 2, "clock": 1}
    assert table.flat_libcell_info[1] == ("X2", 0, 2)


def test_position_refresh_invalidates_geometry_rows_with_same_pin_ids():
    geometry = SimpleNamespace(
        node_names=["u"], pin_names=["A", "Y"], net_names=["n"],
        pin2node_map=[0, 0], pin2net_map=[0, 0], node_master_names=["X1"],
        flat_node2pin_map=[0, 1], flat_node2pin_start_map=[0, 2],
        flat_net2pin_map=[0, 1], flat_net2pin_start_map=[0, 2],
    )
    table = ColumnarPlaceTable(geometry, None, None)
    assert table.node2pin_map[0] == table.net2pin_map[0] == [0, 1]
    table.refresh_positions(SimpleNamespace(**{
        **vars(geometry), "flat_node2pin_map": [1, 0], "flat_net2pin_map": [1, 0],
        "node_master_names": ["X2"],
    }))
    assert table.node2pin_map[0] == table.net2pin_map[0] == [1, 0]
    assert table.node_master_names == ["X2"]


@pytest.mark.parametrize("masters", [None, ["X1", "X2"]])
def test_compact_overlay_reindexes_cached_columnar_topology(masters):
    from dreamplace.ops.placeio_ecc.persistent_timing import _compact_current_pydb

    geometry = SimpleNamespace(
        node_names=["u", "v"], node_master_names=masters, num_nodes=2,
        pin_names=["u:Y", "v:A"], net_names=["n"], clock_net_names=[],
        pin2node_map=np.array([0, 1]), flat_node2pin_map=np.array([0, 1]),
        flat_node2pin_start_map=np.array([0, 1, 2]), flat_net2pin_map=np.array([0, 1]),
        flat_net2pin_start_map=np.array([0, 2]), flat_region_boxes=[[0, 0, 5, 5]],
        flat_region_boxes_start=[0, 1],
    )
    timing = SimpleNamespace(
        flat_libcell_names=["BUF"], flat_libcell_info_indices=np.array([[0, 1]]),
        main_id_2_cell_id_start=[0, 1],
    )
    base = ColumnarPlaceTable(geometry, timing, None)
    caches = ("node_name2id_map", "pin_name2id_map", "net_name2id_map", "node2pin_map",
              "net2pin_map", "_clock_drivers", "rebuffer_clock_boundaries", "regions")
    original = {key: getattr(base, key) for key in caches}
    graph = dict(
        num_pins=4, net2driver_pin_map=[0, 3], net_flat_arcs_start=[0, 1, 2],
        net_flat_arcs=[[0, 2], [3, 1]], pin2net_map=[0, 1, 0, 1],
        flat_inst_arcs_by_level=[], flat_inst_arcs_by_level_start=[0],
        pin_pred_start=[], pin_pred_pin=[], pin_pred_arc_id=[],
    )
    action = {"action_id": 0, "buffer_master_name": "BUF"}
    if masters is not None:
        graph.update(pin_names=["old"], **original)
    current = _compact_current_pydb(base, graph, [action], 0)
    assert not set(caches).intersection(vars(current))
    for key in ("node", "pin", "net"):
        names = getattr(current, key + "_names")
        assert getattr(current, key + "_name2id_map") == dict(zip(names, range(len(names))))
    assert [list(row) for row in current.node2pin_map] == [[0], [1], [2, 3]]
    assert [list(row) for row in current.net2pin_map] == [[0, 2], [3, 1]]
    assert current.node_master_names == (masters or ["", ""]) + ["BUF"]
    for key in caches:
        assert getattr(base, key) is original[key]
        assert getattr(current, key) is not original[key]
    geometry.node_master_names = ["X1"]
    with pytest.raises(ValueError, match="node_master_names"):
        _compact_current_pydb(base, graph, [action], 0)


def test_sizing_dirties_carrier_until_successful_table_read(monkeypatch):
    session = Mock()
    session.physical_table.side_effect = [
        SimpleNamespace(node_master_names=["X1"]), SimpleNamespace(node_master_names=["X2"])
    ]
    session.refresh_timing.return_value = SimpleNamespace(
        timing_parasitics_initialization="none", timing_refresh_mode="incremental_sizing",
        timing_schema_version=2,
    )
    session.apply_sizing.side_effect = [0, 1]
    monkeypatch.setattr(sys.modules[__name__], "PlaceSession", lambda *args: session, raising=False)
    monkeypatch.setattr("dreamplace.ops.placeio_eccdb.timing_schema.validate_timing_schema", lambda table: None)
    backend = EccdbPlaceIOBackend(Database(), SimpleNamespace(with_sta=True))
    assert not backend.pydb.native_state_dirty and backend._carrier_positions_synced
    with pytest.raises(AttributeError):
        backend.pydb.native_state_dirty = True
    backend.pydb.apply_sizing([0], ["X1"])
    assert not backend.pydb.native_state_dirty
    backend.pydb.apply_sizing([0], ["X2"])
    assert backend._timing_carrier_dirty and backend.pydb.native_state_dirty
    backend._carrier_positions_synced = False
    table, _ = PlaceIOFunction.refresh(backend, refresh_mode="incremental_sizing")
    assert not table.native_state_dirty and backend._carrier_positions_synced
    assert table.node_master_names == ["X2"]
    session.physical_table.assert_called_with(fresh=True)


def test_placeobj_passes_generation_lease_to_timing_forward(monkeypatch, timing_backend):
    from dreamplace import PlaceObj
    from dreamplace.ops.timing_propagation.timing_propagation import TimingPropagation

    lease = TimingGenerationLease(timing_backend, id(timing_backend.pydb), 7)
    data = Mock(timing_model_lease=lease, flat_libarc_info=None)
    placedb = Mock(hold_timing_data=None, backend_endpoint_rSlew=None, backend_endpoint_fSlew=None)
    constructor = Mock(side_effect=lambda *args, **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(PlaceObj, "TimingPropagation", constructor)
    owner = SimpleNamespace(op_collections=SimpleNamespace(cell_modeling_op=None))
    op = PlaceObj.PlaceObj.build_timing_propagation_op(owner, SimpleNamespace(), placedb, data)
    assert op.timing_model_lease is lease
    timing_backend.refresh_generation += 1
    with pytest.raises(RuntimeError, match="invalid or replaced native generation"):
        TimingPropagation.forward(op, None, None, None)


@pytest.mark.parametrize("mode", ["python_carrier", "topo", "unknown"])
def test_unsupported_refresh_does_not_invalidate_carrier(timing_backend, mode):
    before = timing_backend.pydb
    with pytest.raises(ValueError, match="unsupported EccDB timing refresh mode"):
        PlaceIOFunction.refresh(timing_backend, refresh_mode=mode)
    timing_backend.read_tables.assert_not_called()
    assert timing_backend.pydb is before and timing_backend.refresh_generation == 7
