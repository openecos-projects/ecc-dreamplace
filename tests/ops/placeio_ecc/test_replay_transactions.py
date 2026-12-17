"""Replay hooks must follow the commit paths used by repair_design."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dreamplace import replay_capture
from dreamplace.ops.placeio_ecc import timing_carrier
from dreamplace.ops.placeio_ecc.backend_caps import DEFAULT_BACKEND_CAPS
from dreamplace.ops.placeio_ecc.place_io import PlaceIOFunction
from dreamplace.ops.placeio_ecc.refresh import RefreshController


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("accepted", [False, True])
def test_replay_captures_only_successful_sizing(monkeypatch, sparse, accepted):
    capture = Mock()
    monkeypatch.setattr(replay_capture, "capture_native_backend", capture)
    summary = {"ok": accepted, "accepted_count": int(accepted)}
    pydb = SimpleNamespace(
        inst_main_id=[0], inst_libcell_offset=[0], main_id_2_cell_id_start=[0, 2],
        flat_libcell_names=["BUF1", "BUF2"], apply_sizing=Mock(return_value=summary),
    )
    raw_db = SimpleNamespace(
        timing_enabled=True, pydb=pydb, backend_caps=DEFAULT_BACKEND_CAPS,
    )
    if sparse:
        result = PlaceIOFunction.apply_sparse_sizing(
            raw_db, [{"node_id": 0, "target_cell_index": 1}],
        )
    else:
        result = PlaceIOFunction.apply_sizing(raw_db, [1], pydb.flat_libcell_names)
    assert result == {**summary, "requested_count": 1}
    pydb.apply_sizing.assert_called_once_with([0], ["BUF2"])
    if accepted:
        capture.assert_called_once_with(raw_db, "sizing_committed", result)
    else:
        capture.assert_not_called()


@pytest.mark.parametrize("backend", ["native", "python_carrier", "committed_carrier"])
def test_refresh_captures_after_either_backend_returns(monkeypatch, backend):
    raw_db = SimpleNamespace(pydb=object())
    if backend == "committed_carrier":
        raw_db.pydb = object.__new__(timing_carrier.CommittedTimingPyDB)
    result = (object(), {"status": "ok"})
    events = []

    def refresh(db, **kwargs):
        assert db is raw_db
        events.append("refresh")
        return result

    def capture(db, phase):
        assert db is raw_db
        events.append(phase)

    native_refresh = Mock(side_effect=refresh)
    carrier_refresh = Mock(side_effect=refresh)
    monkeypatch.setattr(RefreshController, "refresh", native_refresh)
    monkeypatch.setattr(timing_carrier, "refresh_python_timing_carrier", carrier_refresh)
    monkeypatch.setattr(replay_capture, "capture_native_backend", capture)
    mode = "python_carrier" if backend == "python_carrier" else "full_rebuild"
    assert PlaceIOFunction.refresh(raw_db, refresh_mode=mode) is result
    assert events == ["refresh", "topology_refresh_complete"]
    if backend == "native":
        native_refresh.assert_called_once_with(
            raw_db, refresh_mode="full_rebuild", rebuild_mode="full_rebuild",
        )
        carrier_refresh.assert_not_called()
    else:
        carrier_refresh.assert_called_once_with(raw_db)
        native_refresh.assert_not_called()


@pytest.mark.parametrize("inplace", [False, True])
def test_repair_refresh_captures_the_committed_carrier(monkeypatch, inplace):
    raw_db = SimpleNamespace(
        timing_enabled=True,
        pydb=SimpleNamespace(timing_schema_version=2, flat_libcell_names=["BUF1", "BUF2"]),
    )
    new_pydb = object()
    sizing = {"ok": True, "accepted_count": 1, "requested_count": 1}
    refreshed = {"status": "ok"}
    capture = Mock()

    def capture_committed(db, phase):
        assert db.pydb is new_pydb
        capture(db, phase)

    monkeypatch.setattr(PlaceIOFunction, "apply_sparse_sizing", Mock(return_value=sizing))
    monkeypatch.setattr(
        timing_carrier, "apply_inplace_carrier_sizing",
        Mock(return_value=(new_pydb, refreshed) if inplace else None),
    )
    monkeypatch.setattr(
        timing_carrier, "refresh_python_timing_carrier",
        Mock(return_value=(new_pydb, refreshed)),
    )
    monkeypatch.setattr(replay_capture, "capture_native_backend", capture_committed)
    result = PlaceIOFunction.apply_repair_design(
        raw_db, {"resizes": [{"node_id": 0, "target_cell_index": 1}], "actions": []},
    )
    assert result == {
        "status": "committed", "sizing": sizing,
        "buffer": {"status": "skipped", "accepted_count": 0},
        "refresh": refreshed, "requires_refresh": False,
    }
    capture.assert_called_once_with(raw_db, "topology_refresh_complete")
