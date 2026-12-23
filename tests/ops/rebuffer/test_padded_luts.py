"""ECCDB pads each Liberty column independently, including unused axes."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dreamplace.ops.buffer_insertion.buffer_library import _delay_proxy
from dreamplace.ops.net_subgraph_timing.segment_transfer.metadata_adapter import (
    _arc_lut,
)
from dreamplace.ops.placeio_ecc.buffer_session import PlaceIOBufferSession
from dreamplace.ops.rebuffer.timing_model import RebufferTimingModel
from dreamplace.ops.rebuffer.timing_model_payload import _pad_luts
from tests.ops.placeio_ecc.test_timing_carrier import _base


def _mixed_luts():
    dims = np.array(
        [(0, 0), (3, 3), (7, 7), (5, 0), (0, 5), (1, 1), (1, 0), (0, 1)],
        dtype=np.int32,
    )
    dense = []
    ragged = []
    for width, pad in [(49, 0.0), (7, np.inf), (7, np.inf)]:
        dense.append(np.full((len(dims), width), pad))
        ragged.append([])
    for i, (rows, cols) in enumerate(dims):
        for j, size in enumerate((rows * cols or max(rows, cols), rows, cols)):
            row = np.arange(size) + 100 * i + 10 * j
            dense[j][i, :size] = row
            ragged[j].append(row.tolist())
    return (*dense, dims), (*ragged, dims.tolist())


def test_mixed_dense_ragged_and_padded_sequence_luts():
    dense, ragged = _mixed_luts()
    tensors = tuple(torch.tensor(x, dtype=torch.float32) for x in dense)
    for array in dense:
        array.flags.writeable = False
    for inputs in (
        dense,
        tensors,
        ragged,
        tuple(x.tolist() for x in dense),
        tuple(np.array(x, dtype=object) for x in ragged),
    ):
        result = _pad_luts(*inputs)
        for i, (actual, expected) in enumerate(zip(result, dense)):
            assert actual.dtype == (torch.int64 if i == 3 else torch.float64)
            assert actual.is_contiguous() and actual.numpy().flags.writeable
            assert not np.shares_memory(actual.numpy(), expected)
            np.testing.assert_array_equal(actual.numpy(), expected)


def test_empty_single_axis_and_compact_dense_widths():
    for empty in ([], np.empty((0, 0))):
        assert [tuple(x.shape) for x in _pad_luts(empty, empty, empty, [])] == [
            (0, 1),
            (0, 1),
            (0, 1),
            (0, 2),
        ]
    values = np.arange(10.0).reshape(2, 5)
    axis = np.arange(5.0)[None, :].repeat(2, axis=0)
    tables, trans, cap, _ = _pad_luts(values, axis, axis, [(5, 0), (0, 5)])
    np.testing.assert_array_equal(tables, values)
    assert trans[1].isinf().all() and cap[0].isinf().all()
    with pytest.raises(ValueError, match="shorter than required"):
        _pad_luts(values[:, :-1], axis, axis, [(5, 0), (0, 5)])


def test_native_bridge_initializes_with_nonmax_and_one_dimensional_luts():
    base = _base()
    dense, _ = _mixed_luts()
    for field, column in zip(("values", "trans_table", "cap_table", "dim"), dense):
        setattr(base, f"r_check_flat_luts_{field}", column)
    model = RebufferTimingModel(
        base,
        use_pin_offset=False,
        use_native_timing_graph=True,
        use_native_timing_evaluation=True,
    )
    session = PlaceIOBufferSession(SimpleNamespace(pydb=base), timing_model=model)
    session.begin()
    assert session.overlay.native_timing_bridge is not None
    assert session.evaluate()["wns_ps"] == pytest.approx(model.baseline.wns_ps)
    assert (
        RebufferTimingModel(base, use_pin_offset=False)._arcs_info is model._arcs_info
    )


def test_delay_proxy_uses_each_arc_dimension_and_keeps_real_zeroes():
    metadata = SimpleNamespace(
        cell_id_2_arc_id_start=[0, 2],
        f_delay_flat_luts_values=np.array([[1, 2, 3, 0], [0, 0, 0, 0]]),
        f_delay_flat_luts_dim=np.array([[3, 0], [0, 0]]),
        r_delay_flat_luts_values=np.array([[5, 0, 0, 0], [0, 6, 0, 0]]),
        r_delay_flat_luts_dim=np.array([[0, 1], [1, 2]]),
    )
    assert _delay_proxy(metadata, 0) == pytest.approx(17 / 6)
    del metadata.r_delay_flat_luts_dim
    metadata.r_delay_flat_luts_values = [[5], [0, 6]]
    assert _delay_proxy(metadata, 0) == pytest.approx(17 / 6)


def test_segment_transfer_trims_padded_axes_and_rejects_short_ones():
    dense, ragged = _mixed_luts()
    key = ("r", "delay")
    assert _arc_lut({key: dense}, *key, 1) == _arc_lut({key: ragged}, *key, 1)
    ragged[1][1].pop()
    with pytest.raises(ValueError, match="axes do not match dim"):
        _arc_lut({key: ragged}, *key, 1)
