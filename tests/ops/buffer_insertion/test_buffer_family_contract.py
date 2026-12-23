from types import SimpleNamespace

import torch

from dreamplace.ops.buffer_insertion.contract import BufferFamilyContract, BufferFamilyLegalTable


def _multi_vt_metadata():
    return SimpleNamespace(
        flat_libcell_info=torch.tensor(
            [
                [0, 4, 1.0, 0],
                [1, 4, 1.0, 1],
                [2, 4, 2.0, 0],
                [3, 4, 2.0, 1],
            ],
            dtype=torch.float32,
        ),
        flat_libcell_names=[
            "BUFX1_9THVT",
            "BUFX1_9TSVT",
            "BUFX2_9THVT",
            "BUFX2_9TSVT",
        ],
    )


def test_ics55_typed_candidates_require_a_configured_drive_table():
    artifact = BufferFamilyContract(
        _multi_vt_metadata(), candidate_drive_type_mode="four_strength_table"
    ).build_artifact()

    assert artifact["status"] == "unsupported"
    assert artifact["unsupported_reasons"] == ["missing_configured_drive_strength_table"]
    assert artifact["legal_master_names"] == []


def test_exact_master_selects_its_vt_subfamily():
    table, reasons = BufferFamilyLegalTable.from_metadata(
        _multi_vt_metadata(),
        4,
        preferred_master_name="BUFX1_9THVT",
    )

    assert reasons == []
    assert table.legal_master_names == ["BUFX1_9THVT", "BUFX2_9THVT"]


def test_multi_vt_family_remains_unsupported_without_exact_master():
    table, reasons = BufferFamilyLegalTable.from_metadata(
        _multi_vt_metadata(),
        4,
    )

    assert table is None
    assert reasons == ["unsupported_multiple_buffer_vt"]


def test_exact_master_matching_is_case_insensitive_and_trimmed():
    table, reasons = BufferFamilyLegalTable.from_metadata(
        _multi_vt_metadata(),
        4,
        preferred_master_name=" bufx1_9tsvt ",
    )

    assert reasons == []
    assert table.legal_master_names == ["BUFX1_9TSVT", "BUFX2_9TSVT"]


def test_auto_selector_does_not_resolve_multi_vt_ambiguity():
    table, reasons = BufferFamilyLegalTable.from_metadata(
        _multi_vt_metadata(),
        4,
        preferred_master_name="auto:x4",
    )

    assert table is None
    assert reasons == ["unsupported_multiple_buffer_vt"]


def test_unknown_exact_master_does_not_pick_an_arbitrary_vt_subfamily():
    table, reasons = BufferFamilyLegalTable.from_metadata(
        _multi_vt_metadata(),
        4,
        preferred_master_name="BUFX4_9TLVT",
    )

    assert table is None
    assert reasons == ["unsupported_multiple_buffer_vt"]
