from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import numpy as np
import pytest
from dreamplace.ops.buffer_insertion.buffering_lane import _action_digest
from dreamplace.ops.placeio_common.backend_contract import ecc_backend_caps
from dreamplace.ops.placeio_eccdb.place_io import (
    ColumnarPlaceTable,
    EccdbPlaceIOBackend,
    PlaceIOFunction,
)


class CountingPlaceDB(SimpleNamespace):
    @property
    def node_names(self):
        self.node_name_reads += 1
        return self.nodes

    @property
    def flat_libarc_info(self):
        self.arc_scans += 1
        return iter(self.arcs)


class SliceOnlyColumn:
    def __init__(self, expected_slice, values):
        self.expected_slice = expected_slice
        self.values = values

    def __getitem__(self, key):
        assert key == self.expected_slice
        return self.values


@pytest.fixture
def backend():
    backend = EccdbPlaceIOBackend.__new__(EccdbPlaceIOBackend)
    backend.database = SimpleNamespace(
        netlist=SimpleNamespace(find_net_id=lambda name: None, find_instance_id=lambda name: None)
    )
    backend.pydb = CountingPlaceDB(
        nodes=["buffer_coord"],
        net_names=["source", "source__buffer"],
        flat_libcell_names=["BUF", "BUF_ALT", "AMBIGUOUS", "MISSING", "UNUSED"],
        cell_id_2_libpin_id_start=[0, 2, 4, 7, 9, 11],
        flat_lib_pin_names=["A", "Y", "I", "Z", "A", "B", "Y", "A", "Y", "A", "Y"],
        arcs=[
            ("A", "Y", 0, 0),
            ("A", "Y", 0, 1),  # Multiple timing rows can describe the same pin pair.
            ("A", "Z", 0, 2),  # Z is outside the BUF port set.
            ("I", "Z", 1, 0),
            ("A", "Y", 2, 0),
            ("B", "Y", 2, 1),
            ("A", "Z", 3, 0),  # MISSING has no arc within its port set.
            ("Y", "A", 4, 0),
        ],
        arc_scans=0,
        node_name_reads=0,
    )
    return backend


def buffer_action(master, depth, *sinks):
    return {
        "action_kind": "buffer_insert",
        "buffer_master_name": master,
        "net_name": "source",
        "segment_tree_depth": depth,
        "downstream_pin_names": sinks,
        "candidate_location_x_dbu": 2.6,
        "candidate_location_y_dbu": 4.1,
    }


def test_buffer_tree_resolves_requested_masters_in_one_arc_scan(backend):
    actions = [
        buffer_action("BUF", 1, "u0/A", "u1/A"),
        buffer_action("BUF", 0, "u0/A", "u1/A", "u2/A"),
        buffer_action("BUF_ALT", 1, "u2/A"),
        buffer_action("BUF", 2, "u0/A"),
    ]

    rows = backend.buffer_actions(actions)

    assert rows == [
        {
            "action_id": action_id,
            "parent_action_id": parent_id,
            "source_net": "source",
            "instance_name": f"buffer_coord{name_index}",
            "net_name": f"source__buffer{name_index}",
            "master": master,
            "input_pin": input_pin,
            "output_pin": output_pin,
            "sink_pins": sinks,
            "x": 3,
            "y": 4,
        }
        for action_id, parent_id, name_index, master, input_pin, output_pin, sinks in [
            ("1", "", 0, "BUF", "A", "Y", ["u0/A", "u1/A", "u2/A"]),
            ("0", "1", 1, "BUF", "A", "Y", ["u0/A", "u1/A"]),
            ("2", "1", 2, "BUF_ALT", "I", "Z", ["u2/A"]),
            ("3", "0", 3, "BUF", "A", "Y", ["u0/A"]),
        ]
    ]
    assert backend.pydb.arc_scans == 1
    assert backend.pydb._buffer_action_cache.arcs == {"BUF": ("A", "Y"), "BUF_ALT": ("I", "Z")}


def test_buffer_arcs_resolve_new_masters_on_later_batches(backend):
    backend.buffer_actions([buffer_action("BUF", 0, "u0/A")])
    assert backend.pydb.arc_scans == 1
    assert backend.pydb._buffer_action_cache.arcs == {"BUF": ("A", "Y")}

    backend.buffer_actions([buffer_action("BUF_ALT", 0, "u0/A")])
    assert backend.pydb.arc_scans == 2
    assert backend.pydb._buffer_action_cache.arcs == {"BUF": ("A", "Y"), "BUF_ALT": ("I", "Z")}


def test_buffer_arcs_slice_only_the_requested_master(backend):
    pydb = backend.pydb
    pydb.flat_lib_pin_names = SliceOnlyColumn(slice(2, 4), ["I", "Z"])
    pydb.cell_id_2_arc_id_start = [0, 3, 4, 6, 7, 8]
    pydb.flat_libarc_source_ports = SliceOnlyColumn(slice(3, 4), ["I"])
    pydb.flat_libarc_sink_ports = SliceOnlyColumn(slice(3, 4), ["Z"])

    row, = backend.buffer_actions([buffer_action("BUF_ALT", 0, "u0/A")])

    assert (row["input_pin"], row["output_pin"]) == ("I", "Z")
    assert pydb.arc_scans == 0
    assert pydb._buffer_action_cache.arcs == {"BUF_ALT": ("I", "Z")}


def test_buffer_arc_cache_follows_pydb_lifetime(backend):
    original = ref(backend.pydb)
    table_data = vars(backend.pydb).copy()
    alternate = [buffer_action("BUF_ALT", 0, "u0/A")]
    backend.buffer_actions([buffer_action("BUF", 0, "u0/A"), *alternate])

    first, = backend.buffer_actions(alternate)

    assert (first["input_pin"], first["output_pin"], first["instance_name"]) == (
        "I", "Z", "buffer_coord0",
    )
    assert backend.pydb.arc_scans == 1
    backend.pydb = CountingPlaceDB(**(
        table_data | {
            "nodes": ["buffer_coord", "buffer_coord0"],
            "arcs": [("Z", "I", 1, 0)],
        }
    ))
    assert original() is None

    refreshed, = backend.buffer_actions(alternate)

    assert (refreshed["input_pin"], refreshed["output_pin"], refreshed["instance_name"]) == (
        "Z", "I", "buffer_coord1",
    )
    assert backend.pydb.arc_scans == 1
    refreshed_table = ref(backend.pydb)
    backend.pydb = None
    assert refreshed_table() is None


def test_buffer_name_planning_keeps_cached_base_occupancy(backend):
    actions = [buffer_action("BUF", 0, "u0/A")]
    expected = backend.buffer_actions(actions)
    unsupported = buffer_action("BUF", 1, "u1/A")
    unsupported["action_kind"] = "other"

    with pytest.raises(ValueError, match="^unsupported placement buffer action$"):
        backend.buffer_actions([*actions, unsupported])

    assert backend.buffer_actions(actions) == expected
    assert backend.pydb.arc_scans == 1
    assert backend.pydb.node_name_reads == 1
    assert backend.pydb._buffer_action_cache.occupied == {"buffer_coord", "source__buffer"}


@pytest.mark.parametrize("name_type", (bytes, bytearray))
def test_buffer_name_planning_reserves_byte_names(backend, name_type):
    pydb = backend.pydb
    pydb.nodes = ["node", b"macro", name_type(b"buffer_coord")]
    pydb.net_names = ["source", b"other_net", name_type(b"source__buffer")]

    row, = backend.buffer_actions([buffer_action("BUF", 0, "u0/A")])

    assert (row["instance_name"], row["net_name"]) == ("buffer_coord0", "source__buffer0")
    assert pydb._buffer_action_cache.occupied == {"buffer_coord", "source__buffer"}


@pytest.mark.parametrize(
    ("master", "message", "arc_scans"),
    [
        ("AMBIGUOUS", "buffer master 'AMBIGUOUS' has no unique input/output arc", 1),
        ("MISSING", "buffer master 'MISSING' has no unique input/output arc", 1),
        ("UNKNOWN", "'UNKNOWN' is not in list", 0),
    ],
)
def test_invalid_buffer_master_keeps_exact_error(backend, master, message, arc_scans):
    actions = [buffer_action(master, 0, "u0/A")]
    for _ in range(2):
        with pytest.raises(ValueError) as error:
            backend.buffer_actions(actions)

        assert str(error.value) == message
    assert backend.pydb.arc_scans == arc_scans
    assert backend.pydb._buffer_action_cache.arcs == ({master: None} if arc_scans else {})


def test_buffer_order_follows_source_and_segment_without_renumbering_actions(backend):
    def branch(sink, parent, child, ratio):
        return dict(
            buffer_action("BUF", 1, sink),
            segment_parent_node_id=parent,
            segment_child_node_id=child,
            segment_split_ratio=ratio,
        )

    actions = [
        dict(buffer_action("BUF", 0, "other/A"), net_name="z"),
        branch("u1/A", 2, 3, 0.25),
        branch("u2/A", 1, 4, 0.25),
        branch("u3/A", 1, 3, 0.75),
        branch("u4/A", 1, 3, 0.25),
        buffer_action("BUF", 0, "u1/A", "u2/A", "u3/A", "u4/A", "u5/A"),
        branch("u5/A", 1, 3, 0.25),
    ]

    rows = backend.buffer_actions(actions)

    assert [row["action_id"] for row in rows] == ["5", "4", "6", "3", "2", "1", "0"]
    assert [row["parent_action_id"] for row in rows] == ["", "5", "5", "5", "5", "5", ""]


def test_repeaters_on_one_segment_follow_the_current_sink_branch(backend):
    action = dict(
        buffer_action("BUF", 0, "u0/A"),
        segment_parent_node_id=0,
        segment_child_node_id=1,
    )
    rows = backend.buffer_actions([
        dict(action, segment_split_ratio=0.75),
        dict(action, segment_split_ratio=0.25),
    ])
    assert [(row["action_id"], row["parent_action_id"]) for row in rows] == [
        ("1", ""), ("0", "1"),
    ]


def test_buffer_action_cannot_join_split_branches(backend):
    actions = [
        buffer_action("BUF", 0, "u0/A"),
        buffer_action("BUF", 1, "u0/A", "u1/A"),
    ]
    with pytest.raises(ValueError, match="spans current branches"):
        backend.buffer_actions(actions)


def test_optional_segment_fields_and_legacy_overlap(backend):
    first = buffer_action("BUF", None, "u0/A")
    second = buffer_action("BUF", 0, "u1/A")
    first.update(segment_parent_node_id=None, segment_child_node_id=None, segment_split_ratio=None)
    assert [row["action_id"] for row in backend.buffer_actions([second, first])] == ["1", "0"]
    with pytest.raises(ValueError, match="overlap"):
        backend.buffer_actions([first, first])


@pytest.mark.parametrize("ratio", [float("nan"), float("inf"), True, "0.5"])
def test_buffer_order_rejects_invalid_ratio(backend, ratio):
    action = dict(buffer_action("BUF", 0, "u/A"), segment_split_ratio=ratio)
    with pytest.raises(ValueError, match="finite"):
        backend.buffer_actions([action])


def test_buffer_names_follow_source_order_and_use_independent_suffixes(backend):
    backend.pydb.nodes = ["driver", "n__buffer", b"buffer_coord1"]
    backend.pydb.net_names = ["n", "m", "m__buffer0", "buffer_coord0"]
    actions = [
        dict(buffer_action("BUF", 0, "n0/A"), net_name="n"),
        dict(buffer_action("BUF", 0, "m0/A"), net_name="m"),
        dict(buffer_action("BUF", 1, "m0/A"), net_name="m"),
    ]
    rows = backend.buffer_actions(actions)
    assert [(r["instance_name"], r["net_name"], r["parent_action_id"]) for r in rows] == [
        ("buffer_coord", "m__buffer", ""),
        ("buffer_coord2", "m__buffer1", "1"),
        ("buffer_coord3", "n__buffer0", ""),
    ]
    assert backend.buffer_actions(actions) == rows


def test_buffer_net_name_preserves_source_hierarchy_and_escapes(backend):
    source = r"core.bank\[3\].read"
    backend.pydb.net_names = [source, source + "__buffer0"]
    rows = backend.buffer_actions([
        dict(buffer_action("BUF", 0, "u/A"), net_name=source),
        dict(buffer_action("BUF", 1, "u/A"), net_name=source),
    ])
    assert [r["net_name"] for r in rows] == [source + "__buffer", source + "__buffer1"]


def test_buffer_names_skip_hidden_nets_and_vector_bases(backend):
    backend.database.netlist.find_net_id = {"source__buffer0": 0, "buffer_coord0": 23}.get
    backend.database.netlist.find_instance_id = {"buffer_coord1": 0}.get
    backend.pydb.nodes.extend(["source__buffer1[0]", b"source__buffer2[-1][0]"])
    row, = backend.buffer_actions([buffer_action("BUF", 0, "u/A")])
    assert (row["instance_name"], row["net_name"]) == ("buffer_coord2", "source__buffer3")


@pytest.fixture
def live_backend(backend):
    backend.session = Mock()
    backend.session.apply_buffer_actions.return_value = 1
    backend.session.remove_buffer_actions.return_value = 1
    backend.timing_enabled = True
    backend._timing_carrier_dirty = False
    backend.backend_caps = ecc_backend_caps(timing=True, backend="eccdb")
    backend.pydb = ColumnarPlaceTable(
        backend.pydb,
        SimpleNamespace(
            flat_libarc_source_ports=["A"], flat_libarc_sink_ports=["Y"],
            flat_libarc_info_indices=np.array([[0, 0]]),
        ),
        backend,
    )
    return backend


@pytest.mark.parametrize("source", ["timing", "geometry", "arcs"])
def test_buffer_pins_checked_on_every_action_including_cached_masters(live_backend, source):
    table = live_backend.pydb
    assert table.buffer_master_pins is None
    if source != "arcs":
        pairs = [("I", "Z"), None, None, None, None]
        getattr(table, source).buffer_master_pins = pairs
        assert table.buffer_master_pins is pairs
    expected = ("A", "Y") if source == "arcs" else ("I", "Z")
    action = buffer_action("BUF", 0, "u/A")
    action.update(buffer_input_pin_name=expected[0], buffer_output_pin_name=expected[1])
    row, = live_backend.buffer_actions([action])
    assert (row["input_pin"], row["output_pin"]) == expected

    wrong = dict(action, buffer_input_pin_name="wrong")
    partial = dict(action, buffer_output_pin_name=None)
    for invalid in (wrong, partial):
        actions = [action, invalid]
        result = PlaceIOFunction.apply_buffer_actions(
            live_backend, actions, _action_digest(actions)
        )
        assert result["status"] == "rejected" and result["rejected_count"] == 2
        assert not result["requires_refresh"]
    assert not live_backend.session.mock_calls


def test_legacy_non_buffer_family_rejected_even_with_single_arc(backend):
    backend.pydb.buffer_main_type_candidate_indices = [1]
    backend.pydb.flat_libcell_info = [("BUF", 0, 1, 0), ("BUF_ALT", 1, 1, 0)]
    with pytest.raises(ValueError, match="non-buffer master"):
        backend.buffer_actions([buffer_action("BUF", 0, "u/A")])
    row, = backend.buffer_actions([buffer_action("BUF_ALT", 0, "u/A")])
    assert (row["input_pin"], row["output_pin"]) == ("I", "Z")


@pytest.mark.parametrize("pairs", [[], [None], [("A", "A")], [("A", "")], [("A",)]])
def test_native_pin_eligibility_cannot_fall_back_to_a_unique_arc(live_backend, pairs):
    live_backend.pydb.timing.buffer_master_pins = pairs
    actions = [buffer_action("BUF", 0, "u/A")]
    result = PlaceIOFunction.apply_buffer_actions(live_backend, actions, _action_digest(actions))
    assert result["status"] == "rejected"
    assert not live_backend.session.mock_calls


@pytest.mark.parametrize("remove", [False, True])
def test_partial_native_batch_requires_refresh_without_capability_promotion(live_backend, remove):
    from dreamplace.ops.placeio_common.physical_mutation import ECCBufferMutationBackend

    actions = [
        {"action_kind": "buffer_remove", "instance_name": name}
        if remove else buffer_action("BUF", 0, name + "/A")
        for name in ("u0", "u1")
    ]
    backend = ECCBufferMutationBackend(SimpleNamespace(rawdb=live_backend), {"backend": "eccdb"})
    result = backend.commit_buffers(SimpleNamespace(
        actions=actions, action_digest=_action_digest(actions),
        commit_enabled=True, refresh_mode="full_rebuild",
    ))
    assert result["status"] == "failed" and not result["ok"]
    assert result["requested_action_count"] == 2
    assert result["accepted_action_count"] == 1
    assert result["removed_count"] == int(remove)
    assert result["accepted_count"] == int(not remove)
    assert result["native_db_mutated"] and result["topology_mutated"]
    assert result["requires_refresh"] and result["refresh_required"]
    assert not live_backend.backend_caps.supports_buffer_commit


@pytest.mark.parametrize("remove", [False, True])
@pytest.mark.parametrize("mutated", [False, True])
def test_native_buffer_exception_reports_revision_change(live_backend, remove, mutated):
    raw = live_backend
    raw.database.revision = 0
    if remove:
        actions = [{"action_kind": "buffer_remove", "instance_name": name} for name in ("b0", "b1")]
        write = raw.session.remove_buffer_actions
    else:
        actions = [buffer_action("BUF", 0, pin) for pin in ("u0/A", "u1/A")]
        write = raw.session.apply_buffer_actions

    def fail(*args):
        if mutated:
            raw.database.revision += 1
        raise RuntimeError("native buffer error")

    write.side_effect = fail
    result = PlaceIOFunction.apply_buffer_actions(raw, actions, _action_digest(actions))

    write.assert_called_once()
    assert result["ok"] is False
    assert result["message"] == "native buffer error"
    assert result["status"] == ("failed" if mutated else "rejected")
    assert result["accepted_count"] == result["removed_count"] == 0
    assert result["failed_count"] == (len(actions) if mutated else 0)
    assert result["rejected_count"] == (0 if mutated else len(actions))
    assert result["topology_mutated"] is mutated
    assert result["requires_refresh"] is mutated
    assert result["refresh_required"] is mutated
    assert result["accepted_action_count"] == 0
    assert raw._timing_carrier_dirty is mutated


def test_skipped_insert_reports_no_committed_topology(live_backend):
    live_backend.session.apply_buffer_actions.return_value = 0
    actions = [buffer_action("BUF", 0, "u0/A")]
    result = PlaceIOFunction.apply_buffer_actions(live_backend, actions, _action_digest(actions))

    live_backend.session.apply_buffer_actions.assert_called_once()
    assert not result["ok"] and result["status"] == "failed"
    assert result["reason"] == "incomplete_buffer_commit"
    assert result["requested_action_count"] == 1
    assert result["accepted_count"] == result["accepted_action_count"] == 0
    assert result["committed_buffer_instance_names"] == []
    assert "committed_downstream_net_names" not in result
    assert "moved_load_pin_names" not in result
    assert not result["topology_mutated"] and not result["requires_refresh"]
    assert not live_backend.pydb.native_state_dirty


def test_remove_committed_buffers_rejects_missing_action_kind(live_backend):
    actions = [{"instance_name": "u/buf"}]
    with pytest.raises(ValueError, match="rollback requires buffer removals"):
        live_backend.remove_committed_buffers(actions, _action_digest(actions))
    live_backend.session.remove_buffer_actions.assert_not_called()


@pytest.mark.parametrize("count", [0, 1])
def test_remove_buffers_by_name_and_preserve_summary(live_backend, count):
    raw = live_backend
    raw.session.remove_buffer_actions.return_value = count
    actions = [{"action_kind": "buffer_remove", "instance_name": "u/buf"}]
    result = PlaceIOFunction.apply_buffer_actions(raw, actions, _action_digest(actions))
    raw.session.remove_buffer_actions.assert_called_once_with(["u/buf"])
    raw.session.apply_buffer_actions.assert_not_called()
    assert result["ok"] is bool(count)
    assert result["status"] == ("accepted" if count else "failed")
    assert result["requested_action_count"] == 1
    assert result["removed_count"] == count
    assert result["accepted_count"] == result["failed_count"] == result["rejected_count"] == 0
    assert result["accepted_action_count"] == count
    assert raw.backend_caps.supports_buffer_commit == bool(count)
    assert result["removed_buffer_instance_names"] == (["u/buf"] if count else [])
    assert result["committed_buffer_instance_names"] == []
    assert result["topology_mutated"] == result["requires_refresh"] == bool(count)
    assert raw.pydb.native_state_dirty == bool(count)


@pytest.mark.parametrize("count", [None, "2", True])
def test_remove_rejects_malformed_native_count(live_backend, count):
    live_backend.session.remove_buffer_actions.return_value = count
    actions = [{"action_kind": "buffer_remove", "instance_name": name} for name in ("b0", "b1")]
    result = PlaceIOFunction.apply_buffer_actions(live_backend, actions, _action_digest(actions))
    assert result["status"] == "failed" and result["ok"] is False
    assert result["reason"] == "incomplete_buffer_commit"
    assert result["removed_count"] is count
    assert result["removed_buffer_instance_names"] == []
    assert not live_backend.backend_caps.supports_buffer_commit


@pytest.mark.parametrize("name", [None, 42, False, "", "  \t"])
def test_remove_rejects_invalid_name_before_mutating_batch(live_backend, name):
    actions = [
        {"action_kind": "buffer_remove", "instance_name": value}
        for value in ("valid", name)
    ]
    result = PlaceIOFunction.apply_buffer_actions(live_backend, actions, _action_digest(actions))
    assert result["status"] == "rejected"
    assert result["rejected_count"] == 2
    live_backend.session.remove_buffer_actions.assert_not_called()
    assert not live_backend.pydb.native_state_dirty


@pytest.mark.parametrize("case", ["empty", "mixed", "unknown", "tampered", "missing_name"])
def test_buffer_batch_preflight_does_not_mutate(live_backend, case):
    remove = {"action_kind": "buffer_remove", "instance_name": "u/buf"}
    actions = {
        "empty": [],
        "mixed": [remove, buffer_action("BUF", 0, "u/A")],
        "unknown": [{"action_kind": "other"}],
        "tampered": [remove],
        "missing_name": [{"action_kind": "buffer_remove"}],
    }[case]
    digest = "wrong" if case == "tampered" else _action_digest(actions)
    result = PlaceIOFunction.apply_buffer_actions(live_backend, actions, digest)
    assert result["status"] == ("skipped" if not actions else "rejected")
    assert result["ok"] == (not actions)
    assert result["removed_count"] == result["accepted_count"] == 0
    assert not live_backend.pydb.native_state_dirty
    assert not live_backend.session.mock_calls


@pytest.mark.parametrize("mode", ["python_carrier", "incremental_sizing", "bogus", "topo"])
def test_direct_buffer_commit_rejects_bad_mode_before_any_write(live_backend, mode):
    from dreamplace.flows.discrete.buffer_commit import commit_buffer_request_to_ecc
    from dreamplace.ops.placeio_common.physical_mutation import ECCBufferMutationBackend

    owner = SimpleNamespace(sync_native_sizing=Mock())
    placedb = SimpleNamespace(rawdb=live_backend, backend_caps={"backend": "eccdb"})
    actions = [buffer_action("BUF", 0, "u/A")]
    request = SimpleNamespace(
        actions=actions, action_digest=_action_digest(actions),
        commit_enabled=True, refresh_mode=mode,
    )
    with pytest.raises(ValueError, match="EccDB"):
        commit_buffer_request_to_ecc(owner, placedb, SimpleNamespace(), request)
    with pytest.raises(ValueError, match="EccDB"):
        ECCBufferMutationBackend(placedb, placedb.backend_caps).commit_buffers(request)
    owner.sync_native_sizing.assert_not_called()
    assert not live_backend.session.mock_calls


@pytest.mark.parametrize("engine", ["ecc", "eccdb"])
@pytest.mark.parametrize("remove", [False, True])
def test_direct_eccdb_projection_and_commit_rebuild_topology(
    live_backend, engine, remove
):
    import torch
    from dreamplace.flows.discrete.buffer_commit import (
        commit_buffer_request_to_ecc,
        project_window_buffer_request,
    )

    params = SimpleNamespace(place_io_engine=engine)
    placedb = SimpleNamespace(
        rawdb=live_backend, backend_caps={"backend": engine},
        refresh_from_ecc_backend=Mock(return_value={"status": "ok"}),
    )
    actions = (
        [{"action_kind": "buffer_remove", "instance_name": "b0"}]
        if remove
        else [buffer_action("BUF", 0, "u/A")]
    )
    lane = Mock()
    lane._current_state.return_value = SimpleNamespace(activation_param=torch.ones(1))
    lane.project.return_value = SimpleNamespace(projected_buffer_count=1)
    lane.build_commit_request.side_effect = lambda projection, **kwargs: SimpleNamespace(
        actions=actions, action_digest=_action_digest(actions), committed_def_path=None, **kwargs
    )
    owner = SimpleNamespace(params=params, placedb=placedb, lane=lane, sync_native_sizing=Mock())
    request = project_window_buffer_request(owner, None, torch.zeros(2), iteration=1, reason="test")
    assert request.refresh_mode == "full_rebuild"
    result = commit_buffer_request_to_ecc(owner, placedb, params, request)
    assert result["accepted_count"] == 1
    assert result["commit"]["removed_count"] == int(remove)
    assert result["commit"]["accepted_count"] == int(not remove)
    assert live_backend.pydb.native_state_dirty
    if remove:
        live_backend.session.remove_buffer_actions.assert_called_once_with(["b0"])
    else:
        live_backend.session.apply_buffer_actions.assert_called_once()
    placedb.refresh_from_ecc_backend.assert_called_once_with(
        refresh_mode="full_rebuild", rebuild_mode="full_rebuild"
    )


@pytest.mark.parametrize(
    "engine,mode", [("ecc", "full_rebuild"), ("eccdb", "full_rebuild"), ("openroad", "topo")]
)
def test_default_buffer_request_uses_backend_refresh_mode(engine, mode):
    from dreamplace.ops.buffer_insertion.buffering_lane import BufferingOptimizationLane

    lane = BufferingOptimizationLane(
        SimpleNamespace(), placedb=SimpleNamespace(backend_caps={"backend": engine})
    )
    assert lane.build_commit_request().refresh_mode == mode
    assert lane.build_commit_request(refresh_mode="bad").refresh_mode == "bad"
