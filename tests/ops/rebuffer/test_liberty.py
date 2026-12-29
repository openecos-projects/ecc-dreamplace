from types import SimpleNamespace

import numpy as np
import pytest
from dreamplace.ops.rebuffer.liberty import build_liberty_view_from_pydb


def _library(*, padded):
    db = SimpleNamespace(
        dbu=1000,
        flat_libcell_info=[["BUF", 0, 1, 0]],
        flat_libcell_names=["BUF"],
        cell_id_2_libpin_id_start=[0, 2],
        cell_id_2_arc_id_start=[0, 2],
        flat_libarc_info=[["A", "Y", 0, i, 1, 0] for i in range(2)],
    )
    for index, kind in enumerate(("f_delay", "r_delay", "f_trans", "r_trans")):
        prefix = kind + "_flat_luts_"
        dims = [[1, 2], [2, 3]]
        trans = [[0.125], [0.125, 0.25]]
        values = [[0.0] * 2, [index + 1.0] * 6]
        caps = [[1.0, 2.0], [1.0, 2.0, 3.0]]
        if padded:
            values[0].extend([0.0] * 4)
            trans[0].append(np.inf)
            caps[0].append(np.inf)
            dims = np.asarray(dims, dtype=np.int32)
            trans = np.asarray(trans, dtype=np.float32)
            values = np.asarray(values, dtype=np.float64)
            caps = np.asarray(caps, dtype=np.float64)
            setattr(db, prefix + "complete_2d", np.array([1, 1], dtype=np.uint8))
        setattr(db, prefix + "dim", dims)
        setattr(db, prefix + "values", values)
        setattr(db, prefix + "trans_table", trans)
        setattr(db, prefix + "cap_table", caps)
    return db


def test_mixed_sizes_preserve_real_zeros_and_match_ragged_tables():
    expected = build_liberty_view_from_pydb(_library(padded=False))
    actual = build_liberty_view_from_pydb(_library(padded=True))
    assert expected["num_arcs"] == 2
    np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize("kind", ["f_delay", "r_delay", "f_trans", "r_trans"])
def test_incomplete_table_does_not_create_arc_from_padding(kind):
    db = _library(padded=True)
    getattr(db, kind + "_flat_luts_complete_2d")[1] = 0
    view = build_liberty_view_from_pydb(db)
    np.testing.assert_array_equal(view["arc_local_id"], [0])
    np.testing.assert_array_equal(view["cell_arc_start"], [0, 1])


@pytest.mark.parametrize("padded", [False, True])
def test_same_capacity_does_not_hide_different_table_shapes(padded):
    db = _library(padded=padded)
    db.r_trans_flat_luts_dim[1] = [3, 2]
    db.r_trans_flat_luts_trans_table = [[0.125], [0.125, 0.25, 0.5]]
    if padded:
        db.r_trans_flat_luts_trans_table[0].extend([np.inf, np.inf])
    db.r_trans_flat_luts_cap_table = [[1.0, 2.0]] * 2
    view = build_liberty_view_from_pydb(db)
    np.testing.assert_array_equal(view["arc_local_id"], [0])


def test_missing_column_is_unsupported():
    db = _library(padded=True)
    del db.r_delay_flat_luts_cap_table
    view = build_liberty_view_from_pydb(db)
    assert view["status"] == "unsupported"


@pytest.mark.parametrize("field", ["values", "trans_table", "cap_table"])
def test_truncated_dense_row_is_rejected_even_with_valid_flag(field):
    db = _library(padded=True)
    rows = getattr(db, "r_delay_flat_luts_" + field)
    setattr(db, "r_delay_flat_luts_" + field, rows[:, :-1])
    view = build_liberty_view_from_pydb(db)
    np.testing.assert_array_equal(view["arc_local_id"], [0])


@pytest.mark.parametrize("flag", [None, 1, [1], [1, 2], [-1, 1], [0.0, 1.0], [[1, 1], [1, 1]]])
def test_partial_or_invalid_completeness_is_unsupported(flag):
    db = _library(padded=True)
    db.r_trans_flat_luts_complete_2d = flag
    view = build_liberty_view_from_pydb(db)
    assert view["status"] == "unsupported"


def test_ragged_rows_accept_numeric_iterators():
    db = _library(padded=False)
    db.r_delay_flat_luts_values[1] = iter(["2.0"] * 6)
    np.testing.assert_equal(
        build_liberty_view_from_pydb(db),
        build_liberty_view_from_pydb(_library(padded=False)),
    )


def test_empty_columns_have_no_usable_arcs():
    db = _library(padded=True)
    db.flat_libarc_info = []
    db.cell_id_2_arc_id_start = [0, 0]
    for name in vars(db):
        if "_flat_luts_" in name:
            setattr(db, name, [])
    view = build_liberty_view_from_pydb(db)
    assert view["unsupported_reasons"] == ["no_two_dimensional_timing_arcs"]
