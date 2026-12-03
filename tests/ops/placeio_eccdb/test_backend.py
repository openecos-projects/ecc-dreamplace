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
