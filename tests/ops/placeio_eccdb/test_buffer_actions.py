from types import SimpleNamespace

import pytest
from dreamplace.ops.placeio_eccdb.place_io import EccdbPlaceIOBackend


class CountingPlaceDB(SimpleNamespace):
    @property
    def flat_libarc_info(self):
        self.arc_scans += 1
        return iter(self.arcs)


@pytest.fixture
def backend():
    backend = EccdbPlaceIOBackend.__new__(EccdbPlaceIOBackend)
    backend.pydb = CountingPlaceDB(
        node_names=["eccdb_buffer_0"],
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


@pytest.mark.parametrize(
    ("master", "message"),
    [
        ("AMBIGUOUS", "buffer master 'AMBIGUOUS' has no unique input/output arc"),
        ("MISSING", "buffer master 'MISSING' has no unique input/output arc"),
        ("UNKNOWN", "'UNKNOWN' is not in list"),
    ],
)
def test_invalid_buffer_master_keeps_exact_error(backend, master, message):
    with pytest.raises(ValueError) as error:
        backend.buffer_actions([buffer_action(master, 0, "u0/A")])

    assert str(error.value) == message
