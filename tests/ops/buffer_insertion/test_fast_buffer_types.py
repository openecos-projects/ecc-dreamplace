import pytest

from dreamplace.ops.buffer_insertion import fast_buffer_types
from dreamplace.ops.buffer_insertion.fast_buffer_types import (
    fast_buffer_drive_type_table,
    fast_buffer_load_limits,
    fast_buffer_master_names,
)


@pytest.fixture
def characterized(monkeypatch):
    rows = (
        {"name": "BUFX1_9TSVT", "intrinsic_delay": 24.1, "target_load": 0.0055},
        {"name": "DEL4X4_9TLVT", "intrinsic_delay": 62.6, "target_load": 0.0206},
        {"name": "BUFX16_9TLVT", "intrinsic_delay": 22.6, "target_load": 0.0709},
    )
    monkeypatch.setattr(fast_buffer_types, "fast_buffers", lambda pydb: rows)


def test_delay_cells_are_left_out_of_the_candidate_masters(characterized):
    assert fast_buffer_master_names(object()) == ("BUFX1_9TSVT", "BUFX16_9TLVT")


def test_load_limits_follow_the_requested_master_order(characterized):
    assert fast_buffer_load_limits(object(), ("BUFX16_9TLVT", "BUFX1_9TSVT")) == [0.0709, 0.0055]


def test_drive_type_table_maps_masters_to_legal_library_rows():
    library = {
        0: {"master_name": "BUFX16_9TLVT", "cell_id": 607, "buffer_main_type_index": 25},
        1: {"master_name": "BUFX1_9TSVT", "cell_id": 576, "buffer_main_type_index": 25},
    }

    table = fast_buffer_drive_type_table(("BUFX1_9TSVT", "BUFX16_9TLVT"), buffer_library=library)

    assert [(e.master_name, e.bsu_index, e.cell_id) for e in table.entries] == [
        ("BUFX1_9TSVT", 1, 576),
        ("BUFX16_9TLVT", 0, 607),
    ]


def test_drive_type_table_rejects_a_master_outside_the_legal_library():
    with pytest.raises(ValueError, match="absent from legal buffer library: BUFX1_9TSVT"):
        fast_buffer_drive_type_table(("BUFX1_9TSVT",), buffer_library={})
