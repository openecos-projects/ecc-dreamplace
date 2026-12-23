from copy import deepcopy
from types import SimpleNamespace

import pytest
from dreamplace.ops.placeio_ecc import commit_verify
from dreamplace.ops.placeio_ecc.place_io import PlaceIOFunction
from dreamplace.ops.placeio_ecc.repair_profile import RepairProfile


class FakePydb:
    timing_schema_version = 2
    node_names = ()
    pin_names = ()
    net_names = ()

    def __init__(self, timing):
        self.timing = dict(timing)


class FakeBackend:
    """Apply/refresh double whose timing is a function of the committed set."""

    def __init__(self, base, deltas):
        self.base = dict(base)
        self.deltas = dict(deltas)
        self.committed = set()
        self.pydb = FakePydb(self._timing())
        self.timing_enabled = True
        self.calls = []
        self._owner = {}

    def _timing(self):
        wns = self.base["wns_ps"] + sum(self.deltas[i][0] for i in self.committed)
        tns = self.base["tns_ps"] + sum(self.deltas[i][1] for i in self.committed)
        return {"wns_ps": wns, "tns_ps": tns}

    def apply_buffer_actions(self, actions, digest):
        self.calls.append(deepcopy(list(actions)))
        inserted = []
        for action in actions:
            if action.get("action_kind") == "buffer_remove":
                self.committed.discard(self._owner[action["instance_name"]])
                continue
            owner = action["probe_id"]
            name = f"buffer_coord_{owner}"
            self._owner[name] = owner
            self.committed.add(owner)
            inserted.append(name)
        return {
            "status": "accepted",
            "accepted_count": len(actions),
            "removed_count": len(actions) - len(inserted),
            "committed_buffer_instance_names": inserted,
        }

    def refresh(self):
        self.pydb.timing = self._timing()
        return self.pydb, {"status": "ok"}


def _action(index):
    return {
        "action_kind": "buffer_insert",
        "probe_id": index,
        "net_name": f"net{index}",
        "buffer_master_name": "BUFX1H7R",
        "candidate_location_x_dbu": 100 * index,
        "candidate_location_y_dbu": 100 * index,
        "downstream_pin_names": [f"u{index}/a"],
    }


def _install(monkeypatch, backend):
    monkeypatch.setattr(
        PlaceIOFunction,
        "apply_buffer_actions",
        staticmethod(lambda raw_db, actions, digest: backend.apply_buffer_actions(actions, digest)),
    )
    monkeypatch.setattr(
        commit_verify,
        "refresh_python_timing_carrier",
        lambda raw_db: backend.refresh(),
    )


def test_commit_verify_splits_a_regressing_chunk_to_isolate_the_bad_action(monkeypatch):
    backend = FakeBackend(
        {"wns_ps": -100.0, "tns_ps": -1000.0},
        {
            0: (5.0, 50.0),
            1: (5.0, 50.0),
            2: (-80.0, -20000.0),
            3: (5.0, 50.0),
        },
    )
    _install(monkeypatch, backend)
    actions = [_action(index) for index in range(4)]

    result = commit_verify.commit_buffer_actions_verified(
        backend, actions, chunk_size=4, reader=lambda pydb: dict(pydb.timing)
    )

    assert result["status"] == "ok"
    assert result["kept_count"] == 3
    assert result["reverted_count"] == 1
    assert [chunk["status"] for chunk in result["chunks"]] == [
        "split",
        "kept",
        "split",
        "reverted",
        "kept",
    ]
    assert backend.committed == {0, 1, 3}
    assert result["timing_after"] == {"wns_ps": -85.0, "tns_ps": -850.0}


def test_commit_verify_keeps_every_improving_chunk(monkeypatch):
    backend = FakeBackend(
        {"wns_ps": -100.0, "tns_ps": -1000.0},
        {0: (5.0, 50.0), 1: (5.0, 50.0)},
    )
    _install(monkeypatch, backend)

    result = commit_verify.commit_buffer_actions_verified(
        backend, [_action(0), _action(1)], chunk_size=1, reader=lambda pydb: dict(pydb.timing)
    )

    assert [chunk["status"] for chunk in result["chunks"]] == ["kept", "kept"]
    assert result["reverted_count"] == 0
    assert result["timing_after"] == {"wns_ps": -90.0, "tns_ps": -900.0}


def test_profile_accounts_for_verified_refresh_without_changing_commit_results(monkeypatch):
    baseline = {"wns_ps": -100.0, "tns_ps": -1000.0}
    deltas = {0: (5.0, 50.0), 1: (5.0, 50.0)}
    actions = [_action(0), _action(1)]
    before = FakeBackend(baseline, deltas)
    _install(monkeypatch, before)
    expected = commit_verify.commit_buffer_actions_verified(
        before, actions, chunk_size=1, reader=lambda pydb: dict(pydb.timing)
    )
    after = FakeBackend(baseline, deltas)
    _install(monkeypatch, after)
    measured = RepairProfile()
    refresh_profiles = []

    def refresh(raw_db, *, profile):
        refresh_profiles.append(profile)
        with profile.measure("physical_pydb_export_ms"):
            return raw_db.refresh()

    monkeypatch.setattr(commit_verify, "refresh_python_timing_carrier", refresh)
    actual = commit_verify.commit_buffer_actions_verified(
        after, actions, chunk_size=1, reader=lambda pydb: dict(pydb.timing), profile=measured
    )
    assert actual == expected
    assert refresh_profiles == [measured, measured]
    assert set(measured.timings_ms) == {"physical_pydb_export_ms", "native_buffer_commit_ms"}


def test_commit_verify_without_chunking_verifies_one_transaction(monkeypatch):
    backend = FakeBackend(
        {"wns_ps": -100.0, "tns_ps": -1000.0},
        {0: (5.0, 50.0), 1: (5.0, 50.0)},
    )
    _install(monkeypatch, backend)

    result = commit_verify.commit_buffer_actions_verified(
        backend, [_action(0), _action(1)], reader=lambda pydb: dict(pydb.timing)
    )

    assert result["chunk_count"] == 1
    assert result["kept_count"] == 2
    assert result["timing_after"] == {"wns_ps": -90.0, "tns_ps": -900.0}


@pytest.mark.parametrize("chunk_size", [1, 100])
def test_same_net_chain_is_atomic_across_chunking_and_retries(monkeypatch, chunk_size):
    backend = FakeBackend(
        {"wns_ps": -100.0, "tns_ps": -1000.0},
        {0: (5.0, 50.0), 1: (-80.0, -20000.0), 2: (5.0, 50.0)},
    )
    _install(monkeypatch, backend)
    actions = [_action(i) for i in range(3)]
    actions[1]["net_name"] = actions[0]["net_name"]

    result = commit_verify.commit_buffer_actions_verified(
        backend,
        actions,
        chunk_size=chunk_size,
        reader=lambda pydb: pydb.timing,
    )

    assert result["status"] == "ok"
    assert (result["kept_count"], result["reverted_count"]) == (1, 2)
    assert result["timing_after"] == {"wns_ps": -95.0, "tns_ps": -950.0}
    assert [len(call) for call in backend.calls] == (
        [2, 2, 1] if chunk_size == 1 else [3, 3, 2, 2, 1]
    )
    assert [r["verified_status"] for r in result["action_results"]] == [
        "reverted",
        "reverted",
        "kept",
    ]


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), None])
def test_invalid_post_commit_timing_rolls_back_and_fails(monkeypatch, invalid):
    backend = FakeBackend({"wns_ps": -100.0, "tns_ps": -1000.0}, {0: (5.0, 50.0)})
    _install(monkeypatch, backend)

    def reader(pydb):
        if backend.committed:
            return {"wns_ps": invalid, "tns_ps": -950.0}
        return pydb.timing

    result = commit_verify.commit_buffer_actions_verified(backend, [_action(0)], reader=reader)

    assert result["status"] == "timing_failed"
    assert backend.committed == set()
    assert result["timing_after"] == backend.base
    assert result["kept_count"] == 0
    assert result["timing_failed_count"] == 1


def test_refresh_exception_is_undone_and_reported(monkeypatch):
    backend = FakeBackend({"wns_ps": -100.0, "tns_ps": -1000.0}, {0: (5.0, 50.0)})
    _install(monkeypatch, backend)

    def refresh(raw_db):
        if backend.committed:
            raise RuntimeError("unmapped timing endpoint")
        return backend.refresh()

    monkeypatch.setattr(commit_verify, "refresh_python_timing_carrier", refresh)
    result = commit_verify.commit_buffer_actions_verified(
        backend, [_action(0)], reader=lambda pydb: pydb.timing
    )

    assert result["status"] == "refresh_failed"
    assert result["timing_after"] == backend.base
    assert backend.committed == set()
    assert result["action_results"][0]["verified_status"] == "refresh_failed"


def test_commit_verify_skips_without_actions():
    result = commit_verify.commit_buffer_actions_verified(
        SimpleNamespace(pydb=FakePydb({})), [], chunk_size=4
    )

    assert result["status"] == "skipped"
    assert result["reason"] == "no_actions"


def test_missing_baseline_metric_prevents_native_mutation(monkeypatch):
    backend = FakeBackend({"wns_ps": -100.0, "tns_ps": -1000.0}, {0: (5.0, 50.0)})
    _install(monkeypatch, backend)
    result = commit_verify.commit_buffer_actions_verified(
        backend,
        [_action(0)],
        reader=lambda pydb: {"wns_ps": -100.0},
    )

    assert result["status"] == "timing_failed"
    assert backend.calls == []
    assert "timing_after" not in result


def test_partial_native_acceptance_is_reverted_and_cannot_be_kept(monkeypatch):
    backend = FakeBackend(
        {"wns_ps": -100.0, "tns_ps": -1000.0},
        {0: (5.0, 50.0), 1: (5.0, 50.0)},
    )
    _install(monkeypatch, backend)

    def partial(raw_db, actions, digest):
        if actions[0]["action_kind"] == "buffer_remove":
            return backend.apply_buffer_actions(actions, digest)
        return backend.apply_buffer_actions(actions[:1], digest)

    monkeypatch.setattr(PlaceIOFunction, "apply_buffer_actions", staticmethod(partial))
    result = commit_verify.commit_buffer_actions_verified(
        backend,
        [_action(0), _action(1)],
        reader=lambda pydb: pydb.timing,
    )

    assert result["status"] == "commit_failed"
    assert result["kept_count"] == 0
    assert result["timing_after"] == backend.base
    assert backend.committed == set()


def test_unknown_schema_is_rejected_before_native_mutation(monkeypatch):
    backend = FakeBackend({"wns_ps": -100.0, "tns_ps": -1000.0}, {0: (5.0, 50.0)})
    # Schema 2 and 3 share the payload the carrier rebuild consumes; only a
    # genuinely unknown version must block a native mutation.
    backend.pydb.timing_schema_version = 4
    _install(monkeypatch, backend)

    result = commit_verify.commit_buffer_actions_verified(
        backend,
        [_action(0)],
        reader=lambda pydb: pydb.timing,
    )

    assert result["status"] == "unsupported_timing_schema"
    assert backend.calls == []


def test_commit_verify_commits_and_reverts_resize_cell_actions(monkeypatch):
    backend = FakeBackend(
        {"wns_ps": -100.0, "tns_ps": -1000.0},
        {
            0: (5.0, 50.0),
            "resize_10": (10.0, 100.0),
            "resize_20": (-50.0, -500.0),
        },
    )
    _install(monkeypatch, backend)
    sizing_calls = []

    def apply_sparse_sizing(raw_db, resizes):
        node_ids = [int(item["node_id"]) for item in resizes]
        cell_indices = [int(item["target_cell_index"]) for item in resizes]
        sizing_calls.append((node_ids, cell_indices))
        for nid, cid in zip(node_ids, cell_indices, strict=True):
            key = f"resize_{nid}"
            if cid == 0:
                backend.committed.discard(key)
            else:
                backend.committed.add(key)
        return {"ok": True, "accepted_count": len(resizes)}

    monkeypatch.setattr(
        PlaceIOFunction,
        "apply_sparse_sizing",
        staticmethod(apply_sparse_sizing),
    )

    actions = [
        {
            "action_kind": "resize_cell",
            "node_id": 10,
            "instance_name": "u10",
            "previous_cell_index": 0,
            "previous_master_name": "BUF1",
            "target_cell_index": 1,
            "target_master_name": "BUF2",
        },
        {
            "action_kind": "resize_cell",
            "node_id": 20,
            "instance_name": "u20",
            "previous_cell_index": 0,
            "previous_master_name": "BUF1",
            "target_cell_index": 1,
            "target_master_name": "BUF2",
        },
        _action(0),
    ]

    result = commit_verify.commit_buffer_actions_verified(
        backend, actions, chunk_size=1, reader=lambda pydb: dict(pydb.timing)
    )

    assert result["status"] == "ok"
    assert result["kept_count"] == 2
    assert result["reverted_count"] == 1
    assert result["kept_buffer_count"] == result["kept_resize_count"] == 1
    assert [a.get("action_kind") for a in result["kept_actions"]] == [
        "resize_cell",
        "buffer_insert",
    ]
    assert backend.committed == {"resize_10", 0}
    assert sizing_calls == [([10], [1]), ([20], [1]), ([20], [0])]
    assert result["timing_after"] == {"wns_ps": -85.0, "tns_ps": -850.0}

def test_forward_resize_uses_current_node_id_after_buffer_chunk(monkeypatch):
    backend = FakeBackend({"wns_ps": -10.0, "tns_ps": -20.0}, {0: (1.0, 2.0)})
    backend.pydb.node_name2id_map = {"u": 0}
    _install(monkeypatch, backend)

    def refresh(raw_db):
        raw_db.pydb.node_name2id_map = {"buf": 0, "u": 1}
        return raw_db.refresh()

    writes = []

    def resize(raw_db, items):
        writes.extend(items)
        return {"ok": True, "accepted_count": len(items)}

    monkeypatch.setattr(commit_verify, "refresh_python_timing_carrier", refresh)
    monkeypatch.setattr(PlaceIOFunction, "apply_sparse_sizing", staticmethod(resize))
    action = dict(
        action_kind="resize_cell", node_id=0, instance_name="u", net_name="net1",
        previous_cell_index=0, previous_master_name="X1",
        target_cell_index=1, target_master_name="X2",
    )
    result = commit_verify.commit_buffer_actions_verified(
        backend, [_action(0), action], chunk_size=1, reader=lambda table: dict(table.timing)
    )
    assert result["chunk_count"] == result["kept_count"] == 2
    assert writes == [dict(action, node_id=1)]


def test_mixed_rollback_refreshes_legacy_carrier_before_reverting_resize(monkeypatch):
    backend = FakeBackend({"wns_ps": 0.0, "tns_ps": 0.0}, {0: (-1.0, -2.0)})
    backend.pydb.node_name2id_map = {"u": 0}
    _install(monkeypatch, backend)
    writes = []

    def refresh(raw_db):
        raw_db.pydb.node_name2id_map = {"u": 2 if raw_db.committed else 1}
        return raw_db.refresh()

    def resize(raw_db, items):
        writes.extend((item["action_kind"], item["node_id"]) for item in items)
        return {"ok": True, "accepted_count": len(items)}

    monkeypatch.setattr(commit_verify, "refresh_python_timing_carrier", refresh)
    monkeypatch.setattr(PlaceIOFunction, "apply_sparse_sizing", staticmethod(resize))
    action = dict(
        action_kind="resize_cell", node_id=0, instance_name="u", net_name="net0",
        previous_cell_index=0, previous_master_name="X1",
        target_cell_index=1, target_master_name="X2",
    )
    result = commit_verify.commit_buffer_actions_verified(
        backend, [action, _action(0)], reader=lambda table: dict(table.timing)
    )
    assert result["reverted_count"] == 2
    assert writes == [("resize_cell", 0), ("resize_revert", 1)]


@pytest.mark.parametrize("failure", [None, "remove", "resize", "missing_name"])
def test_eccdb_mixed_rollback_resolves_post_removal_node_ids(monkeypatch, failure):
    from unittest.mock import Mock, call

    from dreamplace.ops.placeio_common.backend_contract import ecc_backend_caps
    from dreamplace.ops.placeio_eccdb.place_io import ColumnarPlaceTable, EccdbPlaceIOBackend

    raw = EccdbPlaceIOBackend.__new__(EccdbPlaceIOBackend)
    raw.timing_enabled = True
    raw.backend_caps = ecc_backend_caps(timing=True, backend="eccdb")
    raw.session = Mock()
    raw.session.apply_sizing.side_effect = [1, 0 if failure == "resize" else 1]
    raw.session.apply_buffer_actions.return_value = 1
    raw.session.remove_buffer_actions.return_value = 0 if failure == "remove" else 1
    raw.buffer_actions = Mock(return_value=[
        {"instance_name": "buf", "net_name": "downstream", "sink_pins": ["v:A"]}
    ])
    raw.session.physical_table.return_value = SimpleNamespace(
        node_names=["v", "missing" if failure == "missing_name" else "u"]
    )
    snapshots = iter([["u", "v"], ["buf", "u", "v"], ["v", "u"]])

    def refresh(raw_db):
        names = next(snapshots)
        geometry = SimpleNamespace(node_names=names, pin_names=[], net_names=[])
        timing = SimpleNamespace(
            timing_schema_version=2, inst_main_id=[0] * len(names),
            inst_libcell_offset=[0] * len(names), main_id_2_cell_id_start=[0, 3],
            flat_libcell_names=["X1", "X2", "X3"],
        )
        raw_db.pydb = ColumnarPlaceTable(geometry, timing, raw_db)
        raw_db._timing_carrier_dirty = False
        return raw_db.pydb, {"status": "ok"}

    refresh(raw)
    monkeypatch.setattr(commit_verify, "refresh_python_timing_carrier", refresh)
    resize = dict(
        action_kind="resize_cell", node_id=0, instance_name="u", net_name="net0",
        previous_cell_index=0, previous_master_name="X1",
        target_cell_index=1, target_master_name="X2",
    )
    again = dict(resize, previous_cell_index=1, previous_master_name="X2",
                 target_cell_index=2, target_master_name="X3")
    result = commit_verify.commit_buffer_actions_verified(
        raw, [resize, again, _action(0)],
        reader=lambda table: {"wns_ps": -10.0 if "buf" in table.node_names else 0.0, "tns_ps": 0.0},
    )
    assert result["status"] == ("revert_failed" if failure else "ok")
    raw.session.remove_buffer_actions.assert_called_once_with(["buf"])
    expected = [call([0], ["X3"])]
    if failure not in ("remove", "missing_name"):
        expected.append(call([1], ["X1"]))
    assert raw.session.apply_sizing.call_args_list == expected
    assert result["kept_buffer_count"] == result["kept_resize_count"] == 0
    if failure is None:
        raw.session.physical_table.assert_called_once_with(fresh=True)
        assert list(snapshots) == []
        assert result["chunks"][0]["removed_count"] == 2
        assert result["reverted_count"] == 3 and result["timing_valid"]
        assert not raw.pydb.native_state_dirty
