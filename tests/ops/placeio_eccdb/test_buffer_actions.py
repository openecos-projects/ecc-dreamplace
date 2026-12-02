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
    backend.pydb = CountingPlaceDB(
        nodes=["eccdb_buffer_0"],
        net_names=["source", "eccdb_buffer_net_1"],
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
            "instance_name": f"eccdb_buffer_{name_index}",
            "net_name": f"eccdb_buffer_net_{name_index}",
            "master": master,
            "input_pin": input_pin,
            "output_pin": output_pin,
            "sink_pins": sinks,
            "x": 3,
            "y": 4,
        }
        for action_id, parent_id, name_index, master, input_pin, output_pin, sinks in [
            ("1", "", 2, "BUF", "A", "Y", ["u0/A", "u1/A", "u2/A"]),
            ("0", "1", 3, "BUF", "A", "Y", ["u0/A", "u1/A"]),
            ("2", "1", 4, "BUF_ALT", "I", "Z", ["u2/A"]),
            ("3", "0", 5, "BUF", "A", "Y", ["u0/A"]),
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
        "I", "Z", "eccdb_buffer_2",
    )
    assert backend.pydb.arc_scans == 1
    backend.pydb = CountingPlaceDB(**(
        table_data | {
            "nodes": ["eccdb_buffer_0", "eccdb_buffer_2"],
            "arcs": [("Z", "I", 1, 0)],
        }
    ))
    assert original() is None

    refreshed, = backend.buffer_actions(alternate)

    assert (refreshed["input_pin"], refreshed["output_pin"], refreshed["instance_name"]) == (
        "Z", "I", "eccdb_buffer_3",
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
    assert backend.pydb._buffer_action_cache.occupied == {"eccdb_buffer_0", "eccdb_buffer_net_1"}


@pytest.mark.parametrize("name_type", [bytes, bytearray])
def test_buffer_name_planning_reserves_byte_names(backend, name_type):
    pydb = backend.pydb
    pydb.nodes = ["node", b"macro", name_type(b"eccdb_buffer_0")]
    pydb.net_names = ["source", b"other_net", name_type(b"eccdb_buffer_net_1")]

    row, = backend.buffer_actions([buffer_action("BUF", 0, "u0/A")])

    assert (row["instance_name"], row["net_name"]) == ("eccdb_buffer_2", "eccdb_buffer_net_2")
    assert pydb._buffer_action_cache.occupied == {"eccdb_buffer_0", "eccdb_buffer_net_1"}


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
