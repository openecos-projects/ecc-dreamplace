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
from dreamplace.ops.placeio_eccdb.place_io import (
    ColumnarPlaceTable,
    EccdbPlaceIOBackend,
    PlaceIOFunction,
)
from dreamplace.ops.placeio_eccdb.timing_generation import TimingGenerationLease


class Database:
    pass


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
