from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from dreamplace.ops.placeio_ecc import timing_carrier
from dreamplace.ops.placeio_ecc.backend_caps import DEFAULT_BACKEND_CAPS
from dreamplace.ops.placeio_ecc.place_io import PlaceIOFunction, _original_masters
from dreamplace.ops.placeio_ecc.repair_profile import RepairProfile
from dreamplace.ops.placeio_eccdb.place_io import ColumnarPlaceTable, EccdbPlaceIOBackend


class _FakePyDB(SimpleNamespace):
    timing_schema_version = 2

    def __init__(self):
        self.inst_main_id = [0, 0, 1]
        self.main_id_2_cell_id_start = [0, 2, 3]
        self.inst_libcell_offset = [0, 1, 0]
        self.flat_libcell_names = ["A", "B", "C"]


@pytest.mark.parametrize("profiled", [False, True])
def test_apply_repair_design_keeps_unchanged_nodes_at_current_cell(monkeypatch, profiled):
    captured = {}

    def fake_apply_sizing(raw_db, cell_ids, cell_master_names, **kwargs):
        captured["cell_ids"] = list(cell_ids)
        captured["cell_master_names"] = list(cell_master_names)
        return {"ok": True, "accepted_count": 1, "requested_count": 1}

    monkeypatch.setattr(
        PlaceIOFunction,
        "apply_sizing",
        staticmethod(fake_apply_sizing),
    )
    raw_db = SimpleNamespace(
        timing_enabled=True,
        pydb=_FakePyDB(),
        backend_caps=DEFAULT_BACKEND_CAPS,
    )

    profile = RepairProfile() if profiled else None
    result = PlaceIOFunction.apply_repair_design(
        raw_db,
        {
            "resizes": [{"node_id": 1, "target_cell_index": 0}],
            "actions": [],
        },
        refresh=False,
        profile=profile,
    )

    assert captured["cell_ids"] == [0, 0, 2]
    assert captured["cell_master_names"] == ["A", "B", "C"]
    assert result == {
        "status": "committed",
        "sizing": {"ok": True, "accepted_count": 1, "requested_count": 1},
        "buffer": {"status": "skipped", "accepted_count": 0},
        "refresh": {"status": "skipped"},
        "requires_refresh": True,
    }
    if profile is not None:
        assert profile.commits == {"sizing": result["sizing"]}
        assert profile.timings_ms["native_sizing_commit_ms"] >= 0


def test_apply_repair_design_uses_sparse_sizing_and_syncs_carrier_positions():
    sizing_calls = []
    placement_calls = []

    class FakeEcc:
        @staticmethod
        def write_placement_back(dm, xs, ys):
            placement_calls.append((dm, list(xs), list(ys)))

    pydb = _FakePyDB()
    pydb.num_nodes = 3
    pydb.node_x = [1.0, 2.0, 3.0]
    pydb.node_y = [4.0, 5.0, 6.0]
    pydb.node_master_names = ["A", "B", "C"]
    pydb.apply_sizing = lambda node_ids, target_names: (
        sizing_calls.append((list(node_ids), list(target_names)))
        or {
            "ok": True,
            "accepted_count": len(node_ids),
            "requested_count": len(node_ids),
        }
    )

    raw_db = SimpleNamespace(
        timing_enabled=True,
        pydb=pydb,
        backend_caps=DEFAULT_BACKEND_CAPS,
        dm_inst="dm",
        dm_inst_ptr="dm",
        module=FakeEcc,
        ecc_module=SimpleNamespace(ecc=FakeEcc),
    )

    PlaceIOFunction.apply(raw_db, [10, 20], [40, 50])
    assert placement_calls == [("dm", [10, 20], [40, 50])]
    assert list(pydb.node_x) == [10.0, 20.0, 3.0]
    assert list(pydb.node_y) == [40.0, 50.0, 6.0]
    assert raw_db._carrier_positions_synced is True

    result = PlaceIOFunction.apply_repair_design(
        raw_db,
        {
            "resizes": [{"node_id": 1, "target_cell_index": 0}],
            "actions": [],
        },
        refresh=False,
    )
    assert sizing_calls == [([1], ["A"])]
    assert result["sizing"] == {
        "ok": True,
        "accepted_count": 1,
        "requested_count": 1,
    }


def _mixed_plan():
    return {
        "resizes": [{"node_id": 1, "target_cell_index": 0}],
        "actions": [{"action_kind": "buffer_insert", "net_name": "net0"}],
    }


@pytest.mark.parametrize(
    "node, message",
    [
        (-1, "node -1 is outside ECC PyPlaceDB nodes"),
        (3, "node 3 is outside ECC PyPlaceDB nodes"),
        (1, "node 1 has no Liberty family"),
    ],
)
def test_mixed_plan_preserves_sparse_sizing_validation(node, message):
    table = _FakePyDB()
    table.inst_main_id[1] = -1
    table.apply_sizing = Mock()
    plan = _mixed_plan()
    plan["resizes"][0]["node_id"] = node
    with pytest.raises(ValueError, match=message):
        PlaceIOFunction.apply_repair_design(SimpleNamespace(timing_enabled=True, pydb=table), plan)
    table.apply_sizing.assert_not_called()


@pytest.mark.parametrize(
    "node, family, offset",
    [("bad", 0, 0), (-1, 0, 0), (1, -1, 0), (1, 2, 0), (1, 0, -1), (1, 0, 3)],
)
def test_unresolvable_master_discards_entire_undo_set(node, family, offset):
    table = _FakePyDB()
    table.node_master_names = ["A", "", "C"]
    table.inst_main_id[1] = family
    table.inst_libcell_offset[1] = offset
    assert _original_masters(table, [{"node_id": 0}, {"node_id": node}]) == {}


def test_buffer_rejection_without_original_masters_keeps_resize_dirty(monkeypatch):
    table = SimpleNamespace(timing_schema_version=2)
    raw = SimpleNamespace(timing_enabled=True, pydb=table)
    size = Mock(return_value={"ok": True, "accepted_count": 1})
    monkeypatch.setattr(PlaceIOFunction, "apply_sparse_sizing", size)
    table.apply_buffer_actions = Mock(return_value={
        "status": "rejected", "accepted_count": 0, "rejected_count": 1, "failed_count": 0,
    })

    result = PlaceIOFunction.apply_repair_design(raw, _mixed_plan(), refresh=False)

    size.assert_called_once()
    table.apply_buffer_actions.assert_called_once()
    assert result["status"] == "buffer_rejected"
    assert "revert" not in result
    assert result["native_db_mutated"] is result["topology_mutated"] is True
    assert result["requires_refresh"] is True


def test_invalid_buffer_digest_input_cannot_strand_a_resize():
    plan = _mixed_plan()
    plan["actions"][0]["candidate_location_x_dbu"] = float("nan")
    table = _FakePyDB()
    table.apply_sizing = Mock()
    with pytest.raises(ValueError, match="JSON"):
        PlaceIOFunction.apply_repair_design(SimpleNamespace(timing_enabled=True, pydb=table), plan)
    table.apply_sizing.assert_not_called()


@pytest.mark.parametrize("eccdb", [False, True])
def test_clean_buffer_rejection_restores_original_masters(monkeypatch, eccdb):
    table = _FakePyDB()
    masters = ["A", "B", "C"]

    def size(nodes, names):
        masters[nodes[0]] = names[0]
        return 1 if eccdb else {"ok": True, "accepted_count": 1}

    write = Mock(side_effect=size)
    raw: EccdbPlaceIOBackend | SimpleNamespace
    if eccdb:
        raw = EccdbPlaceIOBackend.__new__(EccdbPlaceIOBackend)
        raw.database = SimpleNamespace(revision=0)
        raw.session = Mock(apply_sizing=write)
        raw.session.apply_buffer_actions.return_value = 0
        monkeypatch.setattr(raw, "buffer_actions", Mock(return_value=[{}]))
        raw.pydb = ColumnarPlaceTable(SimpleNamespace(node_master_names=masters), table, raw)
    else:
        table.apply_sizing = write
        table.apply_buffer_actions = Mock(return_value={
            "status": "rejected", "accepted_count": 0, "rejected_count": 1, "failed_count": 0,
        })
        raw = SimpleNamespace(pydb=table)
    raw.backend_caps = DEFAULT_BACKEND_CAPS
    raw.timing_enabled = True
    refresh = Mock()
    monkeypatch.setattr(timing_carrier, "refresh_python_timing_carrier", refresh)

    result = PlaceIOFunction.apply_repair_design(raw, _mixed_plan())

    assert result["status"] == "buffer_rejected"
    assert result["revert"]["status"] == "reverted"
    assert result["native_db_mutated"] is result["topology_mutated"] is False
    assert result["requires_refresh"] is False
    assert write.call_args_list == [call([1], ["A"]), call([1], ["B"])]
    assert masters == ["A", "B", "C"]
    assert not getattr(raw.pydb, "native_state_dirty", False)
    refresh.assert_not_called()


@pytest.mark.parametrize(
    "failure", ["sizing", "buffer", "dirty_flag", "revert", "revert_exception"],
)
@pytest.mark.parametrize("refresh", ["deferred", "ok", "failed", "exception"])
def test_partial_repair_failure_reports_remaining_mutation(monkeypatch, failure, refresh):
    table = _FakePyDB()
    raw = SimpleNamespace(timing_enabled=True, pydb=table, backend_caps=DEFAULT_BACKEND_CAPS)
    first = {"ok": True, "accepted_count": 1, "failed_count": int(failure == "sizing")}
    undo = RuntimeError("undo error") if failure == "revert_exception" else {
        "ok": True, "accepted_count": 0,
    }
    table.apply_sizing = Mock(side_effect=[first, undo])
    table.apply_buffer_actions = Mock(return_value={
        "status": "accepted", "accepted_count": 0, "rejected_count": 0,
        "failed_count": int(failure == "buffer"),
        "native_db_mutated": failure == "dirty_flag",
    })
    rebuilt = object()
    rebuild = Mock(return_value=(rebuilt, {"status": refresh}))
    if refresh == "exception":
        rebuild.side_effect = RuntimeError("refresh error")
    monkeypatch.setattr(timing_carrier, "refresh_python_timing_carrier", rebuild)

    result = PlaceIOFunction.apply_repair_design(raw, _mixed_plan(), refresh=refresh != "deferred")

    assert result["status"] == ("resize_rejected" if failure == "sizing" else "buffer_rejected")
    assert result["native_db_mutated"] is result["topology_mutated"] is True
    assert result["requires_refresh"] is (refresh != "ok")
    assert table.apply_buffer_actions.call_count == int(failure != "sizing")
    if failure.startswith("revert"):
        assert result["revert"]["status"] == "failed" and table.apply_sizing.call_count == 2
    else:
        assert "revert" not in result and table.apply_sizing.call_count == 1
    if refresh == "deferred":
        rebuild.assert_not_called()
        assert result["refresh"] == {"status": "skipped"}
    else:
        rebuild.assert_called_once_with(raw)
        if refresh == "exception":
            assert result["refresh"] == {"status": "failed", "message": "refresh error"}
        else:
            assert result["refresh"] == {"status": refresh} and raw.pydb is rebuilt
