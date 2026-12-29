from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from dreamplace.ops.placeio_common.backend_contract import ecc_backend_caps
from dreamplace.ops.placeio_ecc import commit_verify
from dreamplace.ops.placeio_ecc.place_io import PlaceIOFunction
from dreamplace.ops.placeio_ecc.repair_profile import RepairProfile
from dreamplace.ops.placeio_eccdb.place_io import ColumnarPlaceTable, EccdbPlaceIOBackend
from dreamplace.ops.placeio_eccdb.timing_generation import TimingGenerationLease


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
        "buffer_master_name": "BUFX1_9TSVT",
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


@pytest.mark.parametrize("resize", [False, True])
def test_partial_native_acceptance_is_reverted_and_cannot_be_kept(monkeypatch, resize):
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
    sizing = Mock(return_value={"ok": True, "accepted_count": 1})
    monkeypatch.setattr(PlaceIOFunction, "apply_sparse_sizing", sizing)
    actions = [_action(0), _action(1)]
    if resize:
        actions.insert(0, _resize())
    result = commit_verify.commit_buffer_actions_verified(
        backend, actions, reader=lambda pydb: pydb.timing,
    )

    assert result["status"] == "commit_failed"
    assert [write.args[1][0]["action_kind"] for write in sizing.call_args_list] == (
        ["resize_cell", "resize_revert"] if resize else []
    )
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


def _resize():
    return dict(
        action_kind="resize_cell", node_id=0, instance_name="u", net_name="net0",
        previous_cell_index=0, previous_master_name="X1",
        target_cell_index=1, target_master_name="X2",
    )


def _record_native_summaries(monkeypatch):
    # C++ records revert status and removals but does not export failure counts.
    from dreamplace.ops.rebuffer import rebuffer_cpp

    run = rebuffer_cpp.run_verified_buffer_commit
    summaries = []

    def verify(actions, prepare, apply, *args, **kwargs):
        def record(items):
            summary = apply(items)
            summaries.append(summary)
            return summary

        return run(actions, prepare, record, *args, **kwargs)

    monkeypatch.setattr(rebuffer_cpp, "run_verified_buffer_commit", verify)
    return summaries


@pytest.mark.parametrize("mutated", [True, False])
def test_verified_sizing_failure_refreshes_only_dirty_timing(monkeypatch, mutated):
    backend = FakeBackend({"wns_ps": -10.0, "tns_ps": -20.0}, {"u": (-2.0, -3.0)})
    backend.refresh = Mock(wraps=backend.refresh)
    _install(monkeypatch, backend)
    summaries = _record_native_summaries(monkeypatch)

    def resize(raw_db, items):
        if mutated:
            raw_db.committed.add("u")
        return {
            "ok": False, "status": "failed" if mutated else "rejected",
            "accepted_count": 0, "failed_count": int(mutated),
            "rejected_count": int(not mutated), "topology_mutated": mutated,
            "requires_refresh": mutated, "message": "sizing error",
        }

    monkeypatch.setattr(PlaceIOFunction, "apply_sparse_sizing", staticmethod(resize))
    result = commit_verify.commit_buffer_actions_verified(
        backend, [_resize(), _action(0)], reader=lambda table: table.timing,
    )

    assert result["core"] == "cpp" and result["status"] == "commit_failed"
    summary, = summaries
    assert summary["accepted_count"] == 0 and not backend.calls
    assert summary["failed_count"] == int(mutated)
    assert summary["rejected_count"] == (0 if mutated else 2)
    assert summary["topology_mutated"] is summary["requires_refresh"] is mutated
    chunk, = result["chunks"]
    assert chunk["commit_status"] == ("failed" if mutated else "rejected")
    assert chunk["message"] == "sizing error"
    assert result["timing_valid"]
    if mutated:
        backend.refresh.assert_called_once_with()
        assert chunk["failed_commit_refresh"] == {"status": "ok"}
        assert result["timing_after"] == {"wns_ps": -12.0, "tns_ps": -23.0}
    else:
        backend.refresh.assert_not_called()
        assert "failed_commit_refresh" not in chunk
        assert result["timing_after"] == backend.base


def test_buffer_rejection_after_sizing_undoes_committed_resize(monkeypatch):
    backend = FakeBackend({"wns_ps": -10.0, "tns_ps": -20.0}, {"u": (2.0, 3.0)})
    _install(monkeypatch, backend)

    def resize(raw_db, items):
        if items[0]["action_kind"] == "resize_cell":
            raw_db.committed.add("u")
        else:
            raw_db.committed.remove("u")
        return {"ok": True, "accepted_count": 1}

    monkeypatch.setattr(PlaceIOFunction, "apply_sparse_sizing", staticmethod(resize))
    monkeypatch.setattr(PlaceIOFunction, "apply_buffer_actions", Mock(return_value={
        "ok": False, "status": "rejected", "accepted_count": 0,
        "failed_count": 0, "rejected_count": 1, "message": "insertion rejected",
        # A backend may echo a planned name even though no insert succeeded.
        "committed_buffer_instance_names": ["planned"],
    }))
    result = commit_verify.commit_buffer_actions_verified(
        backend, [_resize(), _action(0)], reader=lambda table: table.timing,
    )

    assert result["status"] == "commit_failed"
    chunk, = result["chunks"]
    assert chunk["commit_status"] == "failed"
    assert chunk["message"] == "insertion rejected"
    assert chunk["revert_status"] == "accepted" and chunk["removed_count"] == 1
    assert not backend.committed and result["timing_after"] == backend.base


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
    action = _resize()
    result = commit_verify.commit_buffer_actions_verified(
        backend, [action, _action(0)], reader=lambda table: dict(table.timing)
    )
    assert result["reverted_count"] == 2
    assert writes == [("resize_cell", 0), ("resize_revert", 1)]


def _eccdb_raw():
    raw = EccdbPlaceIOBackend.__new__(EccdbPlaceIOBackend)
    raw.database = SimpleNamespace(revision=0)
    raw.timing_enabled = True
    raw.backend_caps = ecc_backend_caps(timing=True, backend="eccdb")
    raw.session = Mock()
    raw.buffer_actions = Mock(return_value=[
        {"instance_name": "buf", "net_name": "downstream", "sink_pins": ["v:A"]}
    ])
    raw.session.apply_sizing.return_value = 1
    return raw


def _eccdb_backend(monkeypatch, snapshots):
    raw = _eccdb_raw()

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
    refresh_spy = Mock(wraps=refresh)
    monkeypatch.setattr(commit_verify, "refresh_python_timing_carrier", refresh_spy)
    return raw, refresh_spy


@pytest.mark.parametrize("refresh_ok", [True, False])
def test_dirty_buffer_error_after_sizing_refreshes_without_partial_undo(monkeypatch, refresh_ok):
    raw, refresh = _eccdb_backend(monkeypatch, iter([["u", "v"], ["buf", "u", "v"]]))
    if not refresh_ok:
        refresh.side_effect = RuntimeError("refresh failed")
    summaries = _record_native_summaries(monkeypatch)

    def fail_insert(*args):
        raw.database.revision += 1
        raise RuntimeError("native insert error")

    raw.session.apply_buffer_actions.side_effect = fail_insert
    result = commit_verify.commit_buffer_actions_verified(
        raw, [_resize(), _action(0)],
        reader=lambda table: {"wns_ps": -10.0 if "buf" in table.node_names else 0.0, "tns_ps": 0.0},
    )

    assert result["core"] == "cpp" and result["status"] == "commit_failed"
    raw.session.apply_buffer_actions.assert_called_once()
    raw.session.apply_sizing.assert_called_once_with([0], ["X2"])
    raw.session.remove_buffer_actions.assert_not_called()
    summary, = summaries
    assert summary["accepted_count"] == 0 and summary["failed_count"] > 0
    assert summary["committed_resizes"] == summary["committed_buffer_instance_names"] == []
    assert summary["topology_mutated"] is summary["requires_refresh"] is True
    chunk, = result["chunks"]
    assert chunk["commit_status"] == "failed" and chunk["message"] == "native insert error"
    assert "revert_status" not in chunk
    refresh.assert_called_once_with(raw)
    if not refresh_ok:
        assert chunk["failed_commit_refresh"]["status"] == "failed"
        assert not result["timing_valid"] and "timing_after" not in result
        assert raw.pydb.native_state_dirty
        return
    assert chunk["failed_commit_refresh"] == {"status": "ok"}
    assert result["timing_valid"] and not raw.pydb.native_state_dirty
    assert result["timing_after"] == {"wns_ps": -10.0, "tns_ps": 0.0}


@pytest.mark.parametrize("resize", [False, True])
def test_eccdb_zero_accept_only_undoes_prior_resize(monkeypatch, resize):
    raw, refresh = _eccdb_backend(monkeypatch, iter([["u", "v"], ["u", "v"]]))
    raw.session.apply_buffer_actions.return_value = 0
    actions = [_resize(), _action(0)] if resize else [_action(0)]
    result = commit_verify.commit_buffer_actions_verified(
        raw, actions, reader=lambda table: {"wns_ps": -10.0, "tns_ps": -20.0},
    )

    assert result["core"] == "cpp" and result["status"] == "commit_failed"
    assert result["timing_valid"] and result["timing_after"] == result["timing_before"]
    raw.session.apply_buffer_actions.assert_called_once()
    raw.session.remove_buffer_actions.assert_not_called()
    raw.session.physical_table.assert_not_called()
    chunk, = result["chunks"]
    assert chunk["committed_buffer_instance_names"] == []
    assert "failed_commit_refresh" not in chunk
    if resize:
        assert raw.session.apply_sizing.call_args_list == [call([0], ["X2"]), call([0], ["X1"])]
        assert chunk["revert_status"] == "accepted" and chunk["removed_count"] == 1
        assert chunk["revert_refresh"] == {"status": "ok"}
        refresh.assert_called_once_with(raw)
    else:
        assert chunk["commit_status"] == "rejected"
        assert "revert_status" not in chunk
        raw.session.apply_sizing.assert_not_called()
        refresh.assert_not_called()


@pytest.mark.parametrize(
    "failure", [None, "remove", "resize", "missing_name", "dirty_remove", "dirty_resize"]
)
def test_eccdb_mixed_rollback_resolves_post_removal_node_ids(monkeypatch, failure):
    snapshots = iter([["u", "v"], ["buf", "u", "v"], ["v", "u"]])
    raw, _ = _eccdb_backend(monkeypatch, snapshots)
    summaries = _record_native_summaries(monkeypatch)

    def fail_write(*args):
        raw.database.revision += 1
        raise RuntimeError("native revert error")

    def apply_sizing(nodes, names):
        if names == ["X3"]:
            return 1
        if failure == "dirty_resize":
            fail_write()
        return 0 if failure == "resize" else 1

    raw.session.apply_sizing.side_effect = apply_sizing
    raw.session.apply_buffer_actions.return_value = 1
    raw.session.remove_buffer_actions.return_value = 0 if failure == "remove" else 1
    if failure == "dirty_remove":
        raw.session.remove_buffer_actions.side_effect = fail_write
    raw.session.physical_table.return_value = SimpleNamespace(
        node_names=["v", "missing" if failure == "missing_name" else "u"]
    )
    resize = _resize()
    again = dict(resize, previous_cell_index=1, previous_master_name="X2",
                 target_cell_index=2, target_master_name="X3")
    result = commit_verify.commit_buffer_actions_verified(
        raw, [resize, again, _action(0)],
        reader=lambda table: {"wns_ps": -10.0 if "buf" in table.node_names else 0.0, "tns_ps": 0.0},
    )
    assert result["status"] == ("revert_failed" if failure else "ok")
    raw.session.remove_buffer_actions.assert_called_once_with(["buf"])
    expected = [call([0], ["X3"])]
    if failure not in ("remove", "dirty_remove", "missing_name"):
        expected.append(call([1], ["X1"]))
    assert raw.session.apply_sizing.call_args_list == expected
    assert result["kept_buffer_count"] == result["kept_resize_count"] == 0
    if failure in {"dirty_remove", "dirty_resize", "resize", "remove"}:
        reverted = summaries[-1]
        # Even a clean resize rejection follows an already applied removal.
        dirty = failure != "remove"
        assert result["chunks"][0]["revert_status"] == ("failed" if dirty else "rejected")
        assert reverted["failed_count"] == int(dirty)
        assert reverted["topology_mutated"] is reverted["requires_refresh"] is dirty
        assert reverted["removed_count"] == int(failure in {"resize", "dirty_resize"})
        assert not result["timing_valid"]
        if failure.startswith("dirty"):
            assert reverted["message"] == "native revert error"
    if failure is None:
        raw.session.physical_table.assert_called_once_with(fresh=True)
        assert list(snapshots) == []
        assert result["chunks"][0]["removed_count"] == 2
        assert result["reverted_count"] == 3 and result["timing_valid"]
        assert not raw.pydb.native_state_dirty


def test_eccdb_early_recovery_refresh_failure_disables_timing(monkeypatch):
    refresh_carrier = commit_verify.refresh_python_timing_carrier
    raw, refresh = _eccdb_backend(monkeypatch, iter([["u", "v"]]))
    reference = raw._setup_reference = object()
    raw.session.apply_buffer_actions.return_value = 1
    raw.session.remove_buffer_actions.return_value = 1
    read_tables = Mock(side_effect=RuntimeError("initial table failure"))
    monkeypatch.setattr(raw, "read_tables", read_tables)

    def fail_before_backend(raw_db):
        if raw_db.pydb is not None:
            return refresh_carrier(raw_db)
        assert raw_db.timing_enabled and raw_db._setup_reference is reference
        raise RuntimeError("early recovery failure")

    refresh.side_effect = fail_before_backend
    result = commit_verify.commit_buffer_actions_verified(
        raw, [_action(0)], reader=lambda table: {"wns_ps": 0.0, "tns_ps": 0.0},
    )

    raw.session.remove_buffer_actions.assert_called_once_with(["buf"])
    read_tables.assert_called_once_with("full_rebuild")
    assert result["status"] == "revert_failed" and result["timing_valid"] is False
    assert "early recovery failure" in result["chunks"][0]["revert_refresh"]["message"]
    assert raw.pydb is None and raw.timing_enabled is False
    assert raw._setup_reference is None


@pytest.mark.parametrize("actions", [[_resize()], [_action(0)], [_resize(), _action(0)]],
                         ids=["resize", "insert", "mixed"])
@pytest.mark.parametrize("failure", [None, "second_refresh", "undo"])
def test_eccdb_refresh_failure_undoes_physical_writes(monkeypatch, actions, failure):
    raw = _eccdb_raw()
    raw.refresh_generation = 0
    raw.repair_library_source = raw.pydb = None
    raw.hold_enabled = False
    raw._remap_setup = True
    reference = raw._setup_reference = Mock()
    monkeypatch.setattr(
        "dreamplace.ops.placeio_eccdb.timing_schema.validate_timing_schema", lambda table: object()
    )
    native = {"u": "X1", "v": "X1"}
    before = native.copy()

    def geometry(*, fresh):
        # Even a resize-only rollback must resolve IDs from the current export.
        nodes = list(reversed(native)) if fresh else list(native)
        return SimpleNamespace(node_names=nodes, node_master_names=[native[n] for n in nodes],
                               pin_names=[], net_names=[])

    def resize(nodes, masters):
        if masters == ["X1"]:
            assert not raw.timing_enabled and raw.pydb is None
            if failure == "undo":
                raw.database.revision += 1
                raise RuntimeError("dirty sizing failure")
        native[geometry(fresh=not raw.timing_enabled).node_names[nodes[0]]] = masters[0]
        return 1

    def insert(rows, digest):
        native[rows[0]["instance_name"]] = "BUF"
        return 1

    def remove(names):
        assert not raw.timing_enabled and raw.pydb is None
        if failure == "undo" and len(actions) == 1:
            return 0
        del native[names[0]]
        return 1

    raw.session.physical_table.side_effect = geometry
    raw.session.apply_sizing.side_effect = resize
    raw.session.apply_buffer_actions.side_effect = insert
    raw.session.remove_buffer_actions.side_effect = remove
    raw.session.refresh_timing.return_value = SimpleNamespace(
        timing_schema_version=2, timing_refresh_mode="full_rebuild",
        timing_preparation_mode="model_only", has_propagated_clock=False,
        timing_parasitics_initialization="none", inst_main_id=[0, 0],
        inst_libcell_offset=[0, 0], main_id_2_cell_id_start=[0, 2], flat_libcell_names=["X1", "X2"],
    )
    initial = raw.read_tables("full_rebuild")
    lease = TimingGenerationLease(raw, id(initial), 0)
    reference.reset_mock()
    read = raw.read_tables

    def read_tables(mode):
        assert mode == "full_rebuild" and raw._setup_reference is reference
        if raw.read_tables.call_count == 1 or failure == "second_refresh":
            raise RuntimeError("injected table failure")
        return read(mode)

    raw.read_tables = Mock(side_effect=read_tables)
    result = commit_verify.commit_buffer_actions_verified(
        raw, actions, reader=lambda table: {
            "wns_ps": 0.0 if table.node_master_names == ["X1", "X1"] else -1.0, "tns_ps": 0.0,
        },
    )
    chunk, = result["chunks"]
    assert result["core"] == "cpp" and chunk["refresh"]["status"] == "failed"
    assert "injected table failure" in chunk["refresh"]["message"]
    assert not lease.is_current()
    if _resize() in actions:
        assert raw.session.apply_sizing.call_args_list == [call([0], ["X2"]), call([1], ["X1"])]
    if _action(0) in actions:
        raw.session.remove_buffer_actions.assert_called_once_with(["buf"])
    if failure != "undo":
        assert native == before and chunk["removed_count"] == len(actions)
        assert raw.read_tables.call_count == 2
    else:
        assert "revert_refresh" not in chunk and raw.read_tables.call_count == 1
        assert chunk["revert_status"] == ("failed" if _resize() in actions else "rejected")
    if failure:
        assert result["status"] == "revert_failed"
        assert result["timing_valid"] is False and result["native_counts_after"] is None
        assert raw.timing_enabled is False and raw.pydb is None
        assert raw.sparse_timing_view is raw._setup_reference is None
        assert raw.backend_caps == ecc_backend_caps(backend="eccdb")
        assert raw.refresh_generation == 0
        return

    assert result["status"] == "refresh_failed" and result["timing_valid"] is True
    assert result["timing_after"] == result["timing_before"]
    assert chunk["revert_refresh"]["status"] == "ok"
    assert raw.timing_enabled is True and raw.refresh_generation == 1
    assert isinstance(raw.pydb, ColumnarPlaceTable) and raw.pydb is not initial
    assert not raw._timing_carrier_dirty and raw._setup_reference is reference
    reference.remap.assert_called_once_with(raw.pydb)
    assert raw.session.physical_table.call_args_list == [
        call(fresh=False), *([call(fresh=True)] if _resize() in actions else []), call(fresh=True),
    ]
