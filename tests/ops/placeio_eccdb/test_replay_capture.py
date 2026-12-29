import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from dreamplace.macroPlaceDB import MacroPlaceDB
from dreamplace.ops.placeio_eccdb.place_io import PlaceIOFunction
from dreamplace.replay_capture import capture_native_backend, initialize


@pytest.mark.parametrize("handle", ["database", "module"])
def test_native_replay_resolves_database_and_legacy_module(tmp_path, monkeypatch, handle):
    replay_geometry = Mock(return_value='{"objects": {}}')
    api = SimpleNamespace(replay_geometry=replay_geometry)
    target = api if handle == "database" else SimpleNamespace(ecc=api)
    backend = SimpleNamespace(**{handle: target})
    monkeypatch.setenv("ECC_REPLAY_CAPTURE_DIR", str(tmp_path))
    monkeypatch.setenv("ECC_REPLAY_START_NS", str(time.monotonic_ns()))

    capture_native_backend(backend, "sizing_committed")

    replay_geometry.assert_called_once_with()
    frame, = tmp_path.glob("dp-native-*.json")
    assert json.loads(frame.read_text(encoding="utf-8"))["phase"] == "sizing_committed"


def test_native_replay_captures_eccdb_sizing_and_placement(tmp_path, monkeypatch):
    native = getattr(pytest.importorskip("ecc_tools_bin.ecc_py"), "eccdb", None)
    if native is None:
        pytest.skip("Installed ECC native module has no eccdb bindings")
    lef = tmp_path / "cells.lef"
    lef.write_text(
        """VERSION 5.8 ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
SITE core
  CLASS CORE ;
  SIZE 1 BY 2 ;
END core
MACRO BUF_X1
  CLASS CORE ;
  SIZE 1 BY 2 ;
  SITE core ;
END BUF_X1
MACRO BUF_X2
  CLASS CORE ;
  SIZE 2 BY 2 ;
  SITE core ;
END BUF_X2
END LIBRARY
""",
        encoding="utf-8",
    )
    definition = tmp_path / "design.def"
    definition.write_text(
        """VERSION 5.8 ;
DESIGN replay ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 20000 ) ;
ROW row core 0 0 N DO 20 BY 1 STEP 1000 0 ;
ROW next core 0 2000 FS DO 20 BY 1 STEP 1000 0 ;
COMPONENTS 1 ;
- u1 BUF_X1 + PLACED ( 1000 0 ) N ;
END COMPONENTS
END DESIGN
""",
        encoding="utf-8",
    )
    database = native.Database.open_lef_def([str(lef)], str(definition))
    params = SimpleNamespace(
        place_io_engine="eccdb",
        placement_sizing_mode="joint",
        scale_factor=1.0,
        shift_factor=(0, 0),
    )
    backend = PlaceIOFunction.read(params, database)
    assert backend.database is database

    # Supply the timing metadata in Python while sizing and moving the live database.
    backend.timing_enabled = True
    backend.pydb.inst_main_id = [0]
    backend.pydb.main_id_2_cell_id_start = [0, 2]
    backend.pydb.inst_libcell_offset = [0]
    refreshed = SimpleNamespace(timing_refresh_mode="incremental_sizing", timing_schema_version=3)
    monkeypatch.setattr(backend, "read_tables", Mock(return_value=refreshed))
    placedb = SimpleNamespace(
        rawdb=backend,
        num_movable_nodes=1,
        node_x=np.zeros(1),
        node_y=np.zeros(1),
        write_sizing_back=lambda: PlaceIOFunction.apply_sizing(backend, [1], ["BUF_X1", "BUF_X2"]),
        write_placement_back=lambda x, y, **kwargs: PlaceIOFunction.apply(backend, x, y),
        refresh_from_ecc_backend=lambda **kwargs: PlaceIOFunction.refresh(backend, **kwargs),
    )
    monkeypatch.setenv("ECC_REPLAY_CAPTURE_DIR", str(tmp_path))
    monkeypatch.setenv("ECC_REPLAY_START_NS", str(time.monotonic_ns()))
    initialize(params)
    sample = Mock()
    monkeypatch.setattr(params._replay_capture, "sample", sample)

    # The repair planner holds this reference while the native session moves cells.
    repair_table = backend.pydb
    original_x = repair_table.node_x
    MacroPlaceDB.apply(placedb, params, [3000], [0])

    assert repair_table.node_x[0] == 3000
    assert original_x[0] == 1000

    backend.read_tables.assert_called_once_with("incremental_sizing")
    sample.assert_not_called()
    frames = [json.loads(path.read_text(encoding="utf-8")) for path in tmp_path.glob("*.json")]
    assert {frame["phase"]: frame["objects"]["inst:u1"]["bbox"] for frame in frames} == {
        "sizing_committed": [1000, 0, 3000, 2000],
        "topology_refresh_complete": [3000, 0, 5000, 2000],
    }
    assert all(frame["state_domain"] == "native_committed" for frame in frames)

    params.placement_sizing_mode = "place_only"
    MacroPlaceDB.apply(placedb, params, [4000], [0])

    sample.assert_called_once()
    assert sample.call_args.args[3] == "native_writeback"
    assert sample.call_args.kwargs == {"committed": True}
    assert backend.refresh_generation == 1

    # The early router consumes the committed DEF before row legalization.
    PlaceIOFunction.apply(backend, [4000.75], [500.75])
    snapshot = tmp_path / "continuous.def"
    database.write_def(str(snapshot))
    assert "+ PLACED ( 4000 500 ) FS" in snapshot.read_text(encoding="utf-8")
