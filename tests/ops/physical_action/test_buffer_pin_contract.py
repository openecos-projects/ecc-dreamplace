"""Regression tests for hardened buffer pin and commit contracts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from dreamplace.ops.buffer_insertion.buffer_library import (
    _positive_input_cap,
    resolve_buffer_libpin_indices,
)
from dreamplace.ops.buffer_insertion.contract import BufferFamilyContract
from dreamplace.ops.physical_action.buffer_action import (
    finalize_buffer_commit_summary,
    is_complete_buffer_commit,
    normalize_buffer_commit_summary,
    parse_declared_buffer_pins,
)
from dreamplace.ops.physical_action.compact_artifact import (
    build_commit_action_candidates_from_entries,
)
from dreamplace.ops.placeio_ecc.buffer_overlay import BufferOverlay
from dreamplace.ops.placeio_ecc.buffer_session import PlaceIOBufferSession, action_digest
from dreamplace.ops.placeio_ecc.place_io import PlaceIOFunction
from dreamplace.ops.placeio_eccdb.place_io import PlaceIOFunction as EccdbPlaceIOFunction
from dreamplace.ops.rebuffer.repair_design import map_buffer_actions


def test_parse_declared_buffer_pins_enforces_atomic_optional_pair():
    assert parse_declared_buffer_pins({}) is None
    assert parse_declared_buffer_pins(
        {"buffer_input_pin_name": None, "buffer_output_pin_name": None}
    ) is None
    assert parse_declared_buffer_pins(
        {"buffer_input_pin_name": "A", "buffer_output_pin_name": "Y"}
    ) == ("A", "Y")

    for bad in (
        {"buffer_input_pin_name": "A"},
        {"buffer_output_pin_name": "Y"},
        {"buffer_input_pin_name": "A", "buffer_output_pin_name": None},
        {"buffer_input_pin_name": "", "buffer_output_pin_name": "Y"},
        {"buffer_input_pin_name": "A", "buffer_output_pin_name": "   "},
        {"buffer_input_pin_name": 123, "buffer_output_pin_name": "Y"},
        {"buffer_input_pin_name": "A", "buffer_output_pin_name": "A"},
    ):
        with pytest.raises(ValueError):
            parse_declared_buffer_pins(bad)


def test_typed_legal_table_fails_closed_on_empty_candidates_and_non_buffers():
    empty_family_meta = SimpleNamespace(
        flat_libcell_names=["INVX1"],
        flat_libcell_info=[("INVX1", 0, 1.0, 0)],
        buffer_main_type_candidate_indices=[],
    )
    table, reasons = BufferFamilyContract(empty_family_meta)._typed_legal_table(["INVX1"])
    assert table is None
    assert reasons == ["INVX1:not_buffer_family"]

    pin_meta = SimpleNamespace(
        flat_libcell_names=["INVX1", "BUFX2"],
        flat_libcell_info=[("INVX1", 0, 1.0, 0), ("BUFX2", 1, 2.0, 0)],
        buffer_main_type_candidate_indices=[0, 1],
        buffer_master_pins=[None, ("I", "Z")],
    )
    table, reasons = BufferFamilyContract(pin_meta)._typed_legal_table(["INVX1"])
    assert table is None
    assert reasons == ["INVX1:not_qualified_buffer"]

    table, reasons = BufferFamilyContract(pin_meta)._typed_legal_table(["BUFX2"])
    assert reasons == []
    assert table is not None
    assert table.legal_buffer_pin_pairs == [("I", "Z")]


def test_positive_input_cap_prefers_canonical_input_pin_over_output_pin_cap():
    metadata = SimpleNamespace(
        cell_id_2_libpin_id_start=[0, 2],
        flat_lib_pin_names=["Z", "I"],
        flat_lib_pin_cap=[0.001, 0.025],
        buffer_master_pins=[("I", "Z")],
    )
    assert _positive_input_cap(metadata, 0) == pytest.approx(0.025)


def test_compact_artifact_preserves_pin_pair_and_rejects_master_mismatch():
    legal_table = {
        "legal_cell_ids": [3],
        "legal_master_names": ["BUFX4"],
        "legal_size_values": [4.0],
        "legal_buffer_pin_pairs": [("I", "Z")],
    }
    entry = {
        "candidate_id": 0,
        "bu": 1,
        "bsu": 0,
        "net_id": 1,
        "net_name": "n1",
        "driver_pin_id": 2,
        "driver_pin_name": "u0/Y",
        "load_pin_id": 3,
        "load_pin_name": "u1/A",
        "downstream_pin_ids": [3],
        "downstream_pin_names": ["u1/A"],
        "x_dbu": 100,
        "y_dbu": 200,
    }
    artifact = build_commit_action_candidates_from_entries([entry], legal_table=legal_table)
    action = artifact["actions"][0]
    assert action["buffer_input_pin_name"] == "I"
    assert action["buffer_output_pin_name"] == "Z"

    with pytest.raises(ValueError, match="disagrees with legal buffer_master_name"):
        build_commit_action_candidates_from_entries(
            [dict(entry, drive_type_master_name="OTHER_BUF")],
            legal_table=legal_table,
        )

    with pytest.raises(ValueError, match="disagree with legal table pins"):
        build_commit_action_candidates_from_entries(
            [dict(entry, buffer_input_pin_name="A", buffer_output_pin_name="Y")],
            legal_table=legal_table,
        )


def test_overlay_validates_pins_handles_mixed_resizes_and_exports_base_removals():
    base_pydb = SimpleNamespace(net_names=["n1"])
    graph = SimpleNamespace(resize_cell=lambda inst, master: {"status": "ok"})
    timing_model = SimpleNamespace(_persistent_graph_bridge=SimpleNamespace(graph=graph))
    overlay = BufferOverlay(base_pydb, timing_model=timing_model)

    with pytest.raises(ValueError):
        overlay.apply(
            [
                {
                    "action_kind": "buffer_insert",
                    "net_name": "n1",
                    "buffer_master_name": "BUFX2",
                    "buffer_input_pin_name": 123,
                    "candidate_location_x_dbu": 10,
                    "candidate_location_y_dbu": 20,
                    "downstream_pin_names": ["u1/A"],
                }
            ]
        )

    overlay.apply(
        [
            {
                "action_kind": "resize_cell",
                "net_name": "n1",
                "node_id": 0,
                "instance_name": "u0",
                "target_cell_index": 2,
                "target_master_name": "AND2X2",
            }
        ]
    )
    assert overlay.remove_session_buffers()["status"] == "skipped"

    removal_overlay = BufferOverlay(base_pydb, timing_model=timing_model)
    removal_overlay.remove_base_buffers(["buf0"])
    exported = removal_overlay.commit_actions()
    assert exported == [{"action_kind": "buffer_remove", "instance_name": "buf0"}]
    assert removal_overlay.summary()["action_digest"] == action_digest(exported)


def test_apply_buffer_actions_normalizes_requested_count_and_checks_completeness():
    summary = normalize_buffer_commit_summary(
        {
            "status": "accepted",
            "ok": True,
            "action_count": 2,
            "accepted_count": 2,
            "rejected_count": 0,
            "failed_count": 0,
        }
    )
    assert summary["requested_action_count"] == 2
    assert is_complete_buffer_commit(summary)

    partial = normalize_buffer_commit_summary(
        {
            "status": "accepted",
            "ok": True,
            "action_count": 2,
            "accepted_count": 1,
            "rejected_count": 1,
            "failed_count": 0,
        }
    )
    assert not is_complete_buffer_commit(partial)

    from dreamplace.ops.placeio_ecc.backend_caps import DEFAULT_BACKEND_CAPS

    raw_db = SimpleNamespace(
        timing_enabled=True,
        pydb=SimpleNamespace(
            apply_buffer_actions=lambda actions, digest: {
                "status": "accepted",
                "ok": True,
                "action_count": len(actions),
                "accepted_count": len(actions),
                "rejected_count": 0,
                "failed_count": 0,
            }
        ),
        backend_caps=DEFAULT_BACKEND_CAPS,
    )
    result = PlaceIOFunction.apply_buffer_actions(raw_db, [{"action_id": 0}], "d")
    assert result["requested_action_count"] == 1
    assert result["accepted_action_count"] == 1

    direct_b1 = normalize_buffer_commit_summary(
        {
            "status": "accepted",
            "action_count": 0,
            "requested_action_count": 3,
            "accepted_action_count": 3,
            "direct_commit_after_b1": True,
        }
    )
    assert direct_b1["requested_action_count"] == 3
    assert is_complete_buffer_commit(direct_b1)
    assert not is_complete_buffer_commit(
        {"status": "accepted", "ok": True, "accepted_action_count": 3}
    )


@pytest.mark.parametrize("accepted", [2, 0], ids=["legacy", "eccdb"])
def test_removal_counts_are_strict_and_idempotent(accepted):
    raw = {
        "status": "accepted",
        "action_count": 2,
        "accepted_count": accepted,
        "removed_count": 2,
    }
    assert is_complete_buffer_commit(raw, expected_count=2, removing=True)
    assert not is_complete_buffer_commit(raw, expected_count=2)
    summary, complete = finalize_buffer_commit_summary(raw, expected_count=2, removing=True)
    assert complete and summary["accepted_action_count"] == 2
    assert summary["accepted_count"] == accepted
    again = finalize_buffer_commit_summary(summary, expected_count=2, removing=True)
    assert again == (summary, True)
    for bad in (1, 3, True, 2.0, "2", None):
        malformed = dict(summary, removed_count=bad)
        assert not is_complete_buffer_commit(malformed, expected_count=2, removing=True)


def test_removal_rejects_conflicting_accepted_count():
    summary, complete = finalize_buffer_commit_summary(
        {"status": "accepted", "action_count": 2, "accepted_count": 1, "removed_count": 2},
        expected_count=2,
        removing=True,
    )
    assert not complete and summary["ok"] is False
    assert summary["status"] == "failed"


def test_empty_batch_does_not_infer_accepts_from_removals():
    from dreamplace.ops.buffer_insertion.buffering_lane import _action_digest
    from dreamplace.ops.placeio_common.physical_mutation import ECCBufferMutationBackend

    raw_db = SimpleNamespace(
        timing_enabled=True,
        pydb=SimpleNamespace(apply_buffer_actions=lambda actions, digest: {"status": "skipped"}),
    )
    backend = ECCBufferMutationBackend(SimpleNamespace(rawdb=raw_db), {"backend": "eccdb"})
    request = SimpleNamespace(
        actions=[],
        action_digest=_action_digest([]),
        commit_enabled=True,
        refresh_mode="full_rebuild",
    )
    summary = backend.commit_buffers(request)
    assert summary["status"] == "skipped"
    assert "accepted_action_count" not in summary


@pytest.mark.parametrize("flag", ["native_db_mutated", "topology_mutated"])
def test_failed_native_buffer_commit_retains_refresh_obligation(flag):
    summary, complete = finalize_buffer_commit_summary(
        {"status": "failed", flag: True, "refresh_required": False, "requires_refresh": False},
        expected_count=1,
    )
    assert not complete and summary["ok"] is False
    assert summary[flag] is summary["refresh_required"] is summary["requires_refresh"] is True


def test_ecc_mutation_backend_downgrades_incomplete_accepted_summary(monkeypatch):
    from dreamplace.ops.buffer_insertion.buffering_lane import _action_digest
    from dreamplace.ops.placeio_common.physical_mutation import ECCBufferMutationBackend

    actions = ({"action_id": 0, "action_kind": "buffer_insert"},)
    request = SimpleNamespace(
        actions=actions,
        action_digest=_action_digest(actions),
        commit_enabled=True,
        refresh_mode="full_rebuild",
        is_noop=False,
        committed_def_path="",
        committed_verilog_path="",
    )
    placedb = SimpleNamespace(rawdb=SimpleNamespace(timing_enabled=True))
    backend = ECCBufferMutationBackend(placedb, {"backend": "ecc"})
    monkeypatch.setattr(
        EccdbPlaceIOFunction,
        "apply_buffer_actions",
        staticmethod(
            lambda _db, _actions, _digest: {
                "status": "accepted",
                "ok": False,
                "action_count": 1,
                "accepted_count": 1,
                "rejected_count": 1,
                "failed_count": 0,
            }
        ),
    )
    res = backend.commit_buffers(request)
    assert res["status"] == "failed"
    assert res["ok"] is False
    assert res["refresh_required"] is False


def test_buffer_legal_table_preserves_canonical_pin_pairs():
    from dreamplace.ops.buffer_insertion.buffering_state_builder import _buffer_legal_table

    library = {
        0: {
            "cell_id": 4,
            "master_name": "BUFX8",
            "legal_size_value": 8.0,
            "buffer_main_type_index": 2,
            "buffer_pin_pair": ("I", "Z"),
        }
    }
    table = _buffer_legal_table(library, [0])
    assert table["legal_buffer_pin_pairs"] == [("I", "Z")]


def test_buffer_session_resize_only_does_not_report_inserted_buffers(monkeypatch):
    import dreamplace.ops.placeio_ecc.timing_carrier as timing_carrier

    pydb = SimpleNamespace(
        net_names=["n1"],
        timing_schema_version=2,
        flat_libcell_names=["AND2X2"],
    )
    raw_db = SimpleNamespace(pydb=pydb, timing_enabled=True, refresh_generation=1)
    graph = SimpleNamespace(resize_cell=lambda inst, master: {"status": "ok"})
    timing_model = SimpleNamespace(_persistent_graph_bridge=SimpleNamespace(graph=graph))
    session = PlaceIOBufferSession(raw_db, timing_model=timing_model)
    session.begin()
    session.apply(
        [
            {
                "action_kind": "resize_cell",
                "net_name": "n1",
                "node_id": 0,
                "instance_name": "u0",
                "target_cell_index": 0,
                "target_master_name": "AND2X2",
            }
        ]
    )
    monkeypatch.setattr(timing_carrier, "require_carrier_schema", lambda _p: None)
    monkeypatch.setattr(
        PlaceIOFunction,
        "apply_sparse_sizing",
        staticmethod(lambda _db, actions: {"ok": True, "accepted_count": len(actions)}),
    )
    monkeypatch.setattr(
        timing_carrier,
        "refresh_python_timing_carrier",
        lambda _db: (pydb, {"status": "ok"}),
    )
    committed = session.commit()
    assert committed["status"] == "committed"
    assert committed["inserted_count"] == 0
    assert committed["resized_count"] == 1
    assert committed["requested_action_count"] == 1


def test_map_buffer_actions_attaches_canonical_pins_and_rejects_non_buffer():
    pydb = SimpleNamespace(
        net_names=["n0"],
        pin_names=["u0:Y", "u1:A"],
        flat_libcell_names=["INVX1", "BUFX4"],
        node_names=["u0", "u1"],
        buffer_master_pins=[None, ("I", "Z")],
    )
    actions, _ = map_buffer_actions(
        {
            "actions": [
                {
                    "net_id": 0,
                    "driver_pin": 0,
                    "downstream_pins": [1],
                    "buffer_cell_index": 1,
                    "x_dbu": 100,
                    "y_dbu": 200,
                }
            ]
        },
        pydb,
    )
    assert actions[0]["buffer_input_pin_name"] == "I"
    assert actions[0]["buffer_output_pin_name"] == "Z"

    with pytest.raises(ValueError, match="non-buffer master"):
        map_buffer_actions(
            {
                "actions": [
                    {
                        "net_id": 0,
                        "driver_pin": 0,
                        "downstream_pins": [1],
                        "buffer_cell_index": 0,
                        "x_dbu": 100,
                        "y_dbu": 200,
                    }
                ]
            },
            pydb,
        )


@pytest.mark.parametrize(
    "bad_summary",
    [
        {"status": "accepted", "ok": True, "action_count": True, "accepted_count": True},
        {"status": "accepted", "ok": True, "action_count": 1.9, "accepted_count": 1.9},
        {"status": "accepted", "ok": True, "action_count": 1.0, "accepted_count": 1.0},
        {"status": "accepted", "ok": True, "action_count": "1", "accepted_count": "1"},
        {
            "status": "accepted",
            "ok": True,
            "requested_action_count": None,
            "action_count": 1,
            "accepted_action_count": 1,
        },
        {
            "status": "accepted",
            "ok": True,
            "requested_action_count": 1,
            "accepted_action_count": 1,
            "rejected_count": 0.5,
        },
    ],
)
def test_strict_buffer_commit_validation_rejects_malformed_counts(bad_summary):
    normalized, complete = finalize_buffer_commit_summary(bad_summary, expected_count=1)
    assert complete is False
    assert normalized["status"] == "failed"
    assert normalized["ok"] is False
    assert normalized["refresh_required"] is False
    assert normalized["requires_refresh"] is False


def test_finalize_downgrades_skipped_for_nonempty_batch_and_preserves_empty_skip():
    downgraded, complete = finalize_buffer_commit_summary(
        {"status": "skipped", "ok": True}, expected_count=2
    )
    assert complete is False
    assert downgraded["status"] == "failed"
    assert downgraded["ok"] is False

    empty, empty_complete = finalize_buffer_commit_summary(
        {"status": "skipped"}, expected_count=0
    )
    assert empty_complete is False
    assert empty["status"] == "skipped"


def test_ecc_mutation_backend_rejects_batch_size_mismatch_without_writing_def_or_verilog(
    monkeypatch,
):
    import dreamplace.ops.placeio_common.physical_mutation as physical_mutation
    from dreamplace.ops.buffer_insertion.buffering_lane import _action_digest
    from dreamplace.ops.placeio_common.physical_mutation import ECCBufferMutationBackend

    actions = (
        {"action_id": 0, "action_kind": "buffer_insert"},
        {"action_id": 1, "action_kind": "buffer_insert"},
    )
    request = SimpleNamespace(
        actions=actions,
        action_digest=_action_digest(actions),
        commit_enabled=True,
        refresh_mode="full_rebuild",
        is_noop=False,
        committed_def_path="/tmp/should_not_write.def",
        committed_verilog_path="/tmp/should_not_write.v",
    )
    def_calls = []
    verilog_calls = []
    placedb = SimpleNamespace(
        rawdb=SimpleNamespace(
            timing_enabled=True,
            module=SimpleNamespace(verilog_save=lambda path: verilog_calls.append(path)),
        )
    )
    backend = ECCBufferMutationBackend(placedb, {"backend": "ecc"})
    monkeypatch.setattr(
        physical_mutation,
        "write_native_def",
        lambda _placedb, path: def_calls.append(path),
    )
    monkeypatch.setattr(
        EccdbPlaceIOFunction,
        "apply_buffer_actions",
        staticmethod(
            lambda _db, _actions, _digest: {
                "status": "accepted",
                "ok": True,
                "action_count": 1,
                "accepted_count": 1,
                "rejected_count": 0,
                "failed_count": 0,
            }
        ),
    )
    res = backend.commit_buffers(request)
    assert res["status"] == "failed"
    assert res["ok"] is False
    assert res["refresh_required"] is False
    assert res["requires_refresh"] is False
    assert def_calls == []
    assert verilog_calls == []


def test_apply_repair_design_rejects_incomplete_accepted_buffer_commit_and_recovers(
    monkeypatch,
):
    import dreamplace.ops.placeio_ecc.timing_carrier as timing_carrier

    refresh_calls = []
    pydb = SimpleNamespace(timing_schema_version=2, flat_libcell_names=["BUFX2"])
    raw_db = SimpleNamespace(timing_enabled=True, pydb=pydb)

    monkeypatch.setattr(timing_carrier, "require_carrier_schema", lambda _p: None)
    monkeypatch.setattr(
        timing_carrier,
        "refresh_python_timing_carrier",
        lambda _db: refresh_calls.append(True) or (pydb, {"status": "ok"}),
    )
    monkeypatch.setattr(
        PlaceIOFunction,
        "apply_buffer_actions",
        staticmethod(
            lambda _db, _actions, _digest: {
                "status": "accepted",
                "ok": True,
                "action_count": 2,
                "accepted_count": 1,
                "rejected_count": 1,
                "failed_count": 0,
            }
        ),
    )

    result = PlaceIOFunction.apply_repair_design(
        raw_db,
        {
            "resizes": [],
            "actions": [
                {"action_kind": "buffer_insert", "net_name": "n0"},
                {"action_kind": "buffer_insert", "net_name": "n1"},
            ],
        },
        refresh=True,
    )
    assert result["status"] == "buffer_rejected"
    assert result["buffer"]["status"] == "failed"
    assert result["buffer"]["ok"] is False
    assert result["buffer"]["refresh_required"] is False
    assert result["native_db_mutated"] is result["topology_mutated"] is True
    assert result["refresh"] == {"status": "ok"}
    assert result["requires_refresh"] is False
    assert refresh_calls == [True]


def test_resolve_buffer_libpin_indices_rejects_conflicts_and_contradictions():
    metadata = SimpleNamespace(
        cell_id_2_libpin_id_start=[0, 2],
        flat_lib_pin_names=["Z", "I"],
        buffer_master_pins=[("I", "Z")],
    )
    assert resolve_buffer_libpin_indices(metadata, 0) == (1, 0)
    assert resolve_buffer_libpin_indices(metadata, 0, pin_pair=("I", "Z")) == (1, 0)

    with pytest.raises(ValueError, match="conflicting canonical buffer pin pairs"):
        resolve_buffer_libpin_indices(metadata, 0, pin_pair=("A", "Y"))

    missing_pin_meta = SimpleNamespace(
        cell_id_2_libpin_id_start=[0, 2],
        flat_lib_pin_names=["A", "Y"],
        buffer_master_pins=[("I", "Z")],
    )
    with pytest.raises(ValueError, match="expected 1 canonical input pin"):
        resolve_buffer_libpin_indices(missing_pin_meta, 0)

    dup_pin_meta = SimpleNamespace(
        cell_id_2_libpin_id_start=[0, 3],
        flat_lib_pin_names=["I", "I", "Z"],
        buffer_master_pins=[("I", "Z")],
    )
    with pytest.raises(ValueError, match="expected 1 canonical input pin"):
        resolve_buffer_libpin_indices(dup_pin_meta, 0)
