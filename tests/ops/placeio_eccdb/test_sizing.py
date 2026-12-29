from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from dreamplace.ops.placeio_common.backend_contract import ecc_backend_caps
from dreamplace.ops.placeio_eccdb import place_io
from dreamplace.ops.placeio_eccdb.place_io import PlaceIOFunction


@pytest.mark.parametrize(
    "before,after,mutated",
    [(3, 3, False), (3, 4, True), (None, 4, False), (3, None, False)],
)
def test_native_sizing_exception_reports_revision_change(before, after, mutated):
    revision = Mock(return_value=before)

    def fail(nodes, names):
        revision.return_value = after
        raise ValueError("native sizing error")

    backend = SimpleNamespace(
        database=SimpleNamespace(revision=revision),
        session=SimpleNamespace(apply_sizing=fail),
        _timing_carrier_dirty=False,
    )
    table = place_io.ColumnarPlaceTable(None, None, backend)
    result = table.apply_sizing([0, 1], ["X2", "X3"])

    assert result["ok"] is False
    assert result["message"] == "native sizing error"
    assert result["status"] == ("failed" if mutated else "rejected")
    assert result["accepted_count"] == 0
    assert result["failed_count"] == (2 if mutated else 0)
    assert result["rejected_count"] == (0 if mutated else 2)
    assert result["topology_mutated"] is mutated
    assert result["requires_refresh"] is mutated
    assert backend._timing_carrier_dirty is mutated


@pytest.fixture
def sizing_backend(monkeypatch):
    monkeypatch.delenv("ECC_REPLAY_CAPTURE_DIR", raising=False)
    pydb = SimpleNamespace(
        inst_main_id=[-1, 0, 1, 0],
        inst_libcell_offset=[-1, 0, 1, 0],
        main_id_2_cell_id_start=[0, 2, 4],
        apply_sizing=Mock(side_effect=lambda nodes, names: {
            "ok": True, "accepted_count": len(nodes), "rejected_count": 0,
        }),
    )
    return SimpleNamespace(
        timing_enabled=True, pydb=pydb, backend_caps=ecc_backend_caps(timing=True),
    )


@pytest.mark.parametrize("make_ids", [list, np.asarray])
def test_sizing_only_writes_changed_nodes_with_families(sizing_backend, make_ids):
    pydb = sizing_backend.pydb
    pydb.inst_main_id = make_ids([-1.5, 0.3, 1.8, 0])
    pydb.inst_libcell_offset = make_ids([-1, 0, 1.7, 0])
    pydb.main_id_2_cell_id_start = make_ids([0, 2.9, 4])

    summary = PlaceIOFunction.apply_sizing(
        sizing_backend, make_ids([-1.2, 0, 2.5, 1]), ["A", "B", "C", "D"],
    )

    pydb.apply_sizing.assert_called_once_with([2, 3], ["C", "B"])
    assert summary == {"ok": True, "accepted_count": 2, "rejected_count": 0, "requested_count": 2}


def test_sizing_rejects_target_matching_overflowed_current_id(sizing_backend):
    pydb = sizing_backend.pydb
    pydb.inst_main_id = [1]
    pydb.main_id_2_cell_id_start = [0, 1, 2]
    pydb.inst_libcell_offset = [2**63 - 1]

    with pytest.raises(ValueError, match="^node 0 sizing target is outside its Liberty family$"):
        PlaceIOFunction.apply_sizing(sizing_backend, [-2**63], ["A", "B"])

    pydb.apply_sizing.assert_not_called()


def test_sizing_respects_current_cell_ids_override(sizing_backend):
    del sizing_backend.pydb.inst_libcell_offset

    summary = PlaceIOFunction.apply_sizing(
        sizing_backend, [-1, 0, 2, 1], np.array(["A", "B", "C", "D"]),
        current_cell_ids=np.array([-1, 1.7, 2.2, 1]),
    )

    sizing_backend.pydb.apply_sizing.assert_called_once_with([1], ["A"])
    assert summary["requested_count"] == 1


@pytest.mark.parametrize(
    "targets",
    [
        pytest.param(np.array([-1, "1", 2.5, True], dtype=object), id="object-array"),
        pytest.param([-1, "1", 2.5, True], id="mixed-list"),
        pytest.param(np.array(["-1", "1", "2", "1"]), id="string-array"),
        pytest.param(np.ma.array([-1, 1, 2, 1], mask=[False] * 4), id="unmasked-array"),
    ],
)
def test_sizing_converts_ids_with_python_int(sizing_backend, targets):
    PlaceIOFunction.apply_sizing(sizing_backend, targets, ["A", "B", "C", "D"])

    sizing_backend.pydb.apply_sizing.assert_called_once_with([1, 2, 3], ["B", "C", "B"])


def test_sizing_converts_numpy_variable_width_strings(sizing_backend):
    string_dtype = getattr(getattr(np, "dtypes", None), "StringDType", None)
    if string_dtype is None:
        pytest.skip("NumPy StringDType is unavailable")
    targets = np.array(["-1", "1", "2", "1"], dtype=string_dtype())
    current = np.array([-1, 0, np.array("3", dtype=string_dtype()), 0], dtype=object)

    PlaceIOFunction.apply_sizing(
        sizing_backend, targets, ["A", "B", "C", "D"], current_cell_ids=current,
    )

    sizing_backend.pydb.apply_sizing.assert_called_once_with([1, 2, 3], ["B", "C", "B"])


@pytest.mark.parametrize("integer", [2**53 + 1, 2**63 - 1])
def test_sizing_preserves_large_integers_in_mixed_numeric_lists(integer):
    converted = place_io._as_int64_1d([integer, 0.0], "cell_ids")

    assert converted.tolist() == [integer, 0]


def test_sizing_collects_changes_across_chunks(sizing_backend, monkeypatch):
    monkeypatch.setattr(place_io, "_SIZING_CHUNK_SIZE", 2)
    convert = Mock(wraps=place_io._as_int64_1d)
    monkeypatch.setattr(place_io, "_as_int64_1d", convert)
    pydb = sizing_backend.pydb
    pydb.inst_main_id = np.array([-1, 0, 1, 0, 1], dtype=np.int32)
    pydb.inst_libcell_offset = np.array([-1, 0, 1, 0, 1], dtype=np.int32)
    targets = np.array([-1, 1, 2, 0, 2], dtype=np.int32)

    summary = PlaceIOFunction.apply_sizing(sizing_backend, targets, ["A", "B", "C", "D"])

    pydb.apply_sizing.assert_called_once_with([1, 2, 4], ["B", "C", "C"])
    assert summary["requested_count"] == 3
    sizes = [(name, len(values)) for (values, name), _ in convert.call_args_list]
    for name in ("cell_ids", "inst_main_id"):
        assert [size for field, size in sizes if field == name] == [2, 2, 1]
    assert [size for field, size in sizes if field == "inst_libcell_offset"] == [1, 2, 1]
    assert sizes.count(("main_id_2_cell_id_start", 3)) == 1


@pytest.mark.parametrize("chunk_size", [1, 2])
@pytest.mark.parametrize(
    "offsets",
    [
        pytest.param([None, 0], id="list"),
        pytest.param(np.array([None, 0], dtype=object), id="object-array"),
        pytest.param(np.ma.array([0, 0], mask=[True, False]), id="masked-array"),
    ],
)
def test_sizing_skips_unused_offsets(sizing_backend, monkeypatch, chunk_size, offsets):
    monkeypatch.setattr(place_io, "_SIZING_CHUNK_SIZE", chunk_size)
    pydb = sizing_backend.pydb
    pydb.inst_main_id = [-1, 0]
    pydb.inst_libcell_offset = offsets

    summary = PlaceIOFunction.apply_sizing(sizing_backend, [-1, 1], ["A", "B"])

    pydb.apply_sizing.assert_called_once_with([1], ["B"])
    assert summary == {"ok": True, "accepted_count": 1, "rejected_count": 0, "requested_count": 1}


def test_sizing_rejects_masked_offset_for_node_with_family(sizing_backend):
    pydb = sizing_backend.pydb
    pydb.inst_main_id = [-1, 0]
    pydb.inst_libcell_offset = np.ma.array([0, 0], mask=[False, True])

    with pytest.raises(ValueError, match="^inst_libcell_offset must not contain masked values$"):
        PlaceIOFunction.apply_sizing(sizing_backend, [-1, 1], ["A", "B"])

    pydb.apply_sizing.assert_not_called()


@pytest.mark.parametrize(
    "main_ids, message",
    [
        ([-1, 0, 1, 0], "sizing target is outside its Liberty family"),
        ([-1, 0, -1, 0], "has no Liberty family"),
    ],
)
def test_sizing_aborts_on_first_invalid_node_in_later_chunk(
    sizing_backend, monkeypatch, main_ids, message,
):
    monkeypatch.setattr(place_io, "_SIZING_CHUNK_SIZE", 2)
    pydb = sizing_backend.pydb
    pydb.inst_main_id = main_ids

    with pytest.raises(ValueError, match=f"^node 2 {message}$"):
        PlaceIOFunction.apply_sizing(sizing_backend, [-1, 1, 0, -1], ["A", "B", "C", "D"])

    pydb.apply_sizing.assert_not_called()


@pytest.mark.parametrize(
    "main_ids, starts, offsets, targets",
    [
        ([], [], [], []),
        ([-1, -2], [], [], [-1, -7]),
        ([-1, 0, 0], [0, 2], [-1, 0, 1], [-1, 0, 1]),
    ],
)
def test_sizing_skips_noop_transactions(sizing_backend, main_ids, starts, offsets, targets):
    pydb = sizing_backend.pydb
    pydb.inst_main_id = main_ids
    pydb.main_id_2_cell_id_start = starts
    pydb.inst_libcell_offset = offsets

    summary = PlaceIOFunction.apply_sizing(sizing_backend, targets, ["A", "B"])

    assert summary == {"ok": True, "accepted_count": 0, "requested_count": 0, "rejected_count": 0}
    pydb.apply_sizing.assert_not_called()


@pytest.mark.parametrize(
    "main_ids, starts, targets, message",
    [
        ([0, -1], [0, 2], [2, 0], "node 0 sizing target is outside its Liberty family"),
        ([-1, 0], [0, 2], [0, 2], "node 0 has no Liberty family"),
        ([-1, -2], [], [-1, 0], "node 1 has no Liberty family"),
        ([0, 0], [0, 3], [0, 2], "node 1 sizing target is outside its Liberty family"),
        ([0, 0], [0, 2], [0, -1], "node 1 sizing target is outside its Liberty family"),
    ],
)
def test_sizing_reports_first_invalid_node(sizing_backend, main_ids, starts, targets, message):
    pydb = sizing_backend.pydb
    pydb.inst_main_id = main_ids
    pydb.main_id_2_cell_id_start = starts
    pydb.inst_libcell_offset = [0, 0]

    with pytest.raises(ValueError, match=f"^{message}$"):
        PlaceIOFunction.apply_sizing(sizing_backend, targets, ["A", "B"])

    pydb.apply_sizing.assert_not_called()


@pytest.mark.parametrize(
    "targets, current, message",
    [
        ([], None, "sizing target count does not match ECC PyPlaceDB nodes"),
        ([np.nan], None, "sizing target count does not match ECC PyPlaceDB nodes"),
        ([-1, 0, 3, 0], [], "sizing source count does not match target nodes"),
    ],
)
def test_sizing_checks_input_lengths(sizing_backend, targets, current, message):
    with pytest.raises(ValueError, match=f"^{message}$"):
        PlaceIOFunction.apply_sizing(sizing_backend, targets, [], current_cell_ids=current)

    sizing_backend.pydb.apply_sizing.assert_not_called()


@pytest.mark.parametrize("name", ["cell_ids", "current_cell_ids"])
@pytest.mark.parametrize(
    "ids, message",
    [
        pytest.param(np.array(1), "must be 1D", id="scalar"),
        pytest.param(np.array([[1], [0]]), "must be 1D", id="column"),
        pytest.param([np.nan, 0], "must contain finite values", id="nan"),
        pytest.param([np.inf, 0], "must contain finite values", id="inf"),
        pytest.param(
            np.array([np.nan, 0], dtype=object), "must contain finite values", id="object-nan",
        ),
        pytest.param(
            np.ma.array([1, 0], mask=[True, False]),
            "must not contain masked values",
            id="masked-array",
        ),
        pytest.param(
            np.array([np.ma.masked, 0], dtype=object),
            "must not contain masked values",
            id="masked-object",
        ),
    ],
)
def test_sizing_rejects_invalid_ids_before_writeback(sizing_backend, name, ids, message):
    pydb = sizing_backend.pydb
    pydb.inst_main_id = [0, 0]
    pydb.inst_libcell_offset = [0, 0]
    sizing_ids = {"cell_ids": [0, 1]}
    sizing_ids[name] = ids

    with pytest.raises(ValueError, match=f"^{name} {message}$"):
        PlaceIOFunction.apply_sizing(sizing_backend, cell_master_names=["A", "B"], **sizing_ids)

    pydb.apply_sizing.assert_not_called()


def test_sizing_rejects_masked_values_before_processing_chunks(sizing_backend, monkeypatch):
    monkeypatch.setattr(place_io, "_SIZING_CHUNK_SIZE", 2)
    targets = np.ma.array([0, 0, 3, 0], mask=[False, False, False, True])

    with pytest.raises(ValueError, match="^cell_ids must not contain masked values$"):
        PlaceIOFunction.apply_sizing(sizing_backend, targets, ["A", "B", "C", "D"])

    sizing_backend.pydb.apply_sizing.assert_not_called()


@pytest.mark.parametrize("name", ["cell_ids", "current_cell_ids"])
@pytest.mark.parametrize(
    "ids",
    [
        pytest.param([1 + 2j, 0], id="complex-list"),
        pytest.param(np.array([1 + 2j, 0], dtype=object), id="object-complex"),
        pytest.param(np.array([np.complex64(1 + 2j), 0], dtype=object), id="object-numpy-complex"),
        pytest.param(np.array([np.array([1]), 0], dtype=object), id="object-1d-array"),
        pytest.param(np.array([1, 0], dtype="timedelta64[ns]"), id="timedelta"),
    ],
)
def test_sizing_rejects_non_real_ids_before_writeback(sizing_backend, name, ids):
    pydb = sizing_backend.pydb
    pydb.inst_main_id = [0, 0]
    pydb.inst_libcell_offset = [0, 0]
    pydb.main_id_2_cell_id_start = [0, 2]
    sizing_ids = {"cell_ids": [0, 0]}
    sizing_ids[name] = ids

    with pytest.raises(TypeError, match=f"^{name} must contain real numeric values$"):
        PlaceIOFunction.apply_sizing(sizing_backend, cell_master_names=["A", "B"], **sizing_ids)

    pydb.apply_sizing.assert_not_called()


@pytest.mark.parametrize(
    "targets",
    [
        pytest.param(np.array([2**63, 1], dtype=np.uint64), id="uint64"),
        pytest.param([2**63, 1], id="python-int"),
        pytest.param([2**64, 1], id="object-positive-int"),
        pytest.param([-2**63 - 1, 1], id="object-negative-int"),
        pytest.param(np.array([1e20, 1.0]), id="positive-float64"),
        pytest.param(np.array([-1e20, 1.0]), id="negative-float64"),
        pytest.param(np.array([float(2**63), 1], dtype=object), id="object-float-boundary"),
    ],
)
def test_sizing_rejects_overflowing_targets_before_writeback(sizing_backend, targets):
    pydb = sizing_backend.pydb
    pydb.inst_main_id = [-1, 0]
    pydb.inst_libcell_offset = [-1, 0]
    pydb.main_id_2_cell_id_start = [0, 2]

    with pytest.raises(ValueError, match="^cell_ids contains out-of-range int64 values$"):
        PlaceIOFunction.apply_sizing(sizing_backend, targets, ["A", "B"])

    pydb.apply_sizing.assert_not_called()
