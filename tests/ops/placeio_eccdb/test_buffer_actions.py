from types import SimpleNamespace
from weakref import ref

import pytest
from dreamplace.ops.placeio_eccdb.place_io import EccdbPlaceIOBackend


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


@pytest.mark.parametrize("name_type", [bytes, bytearray])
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
