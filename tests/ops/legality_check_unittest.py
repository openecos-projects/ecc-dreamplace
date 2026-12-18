"""Check grid rounding and physical overlaps with native CPU operators."""

import pytest
import torch

from dreamplace.ops.legality_check import legality_check_cpp


def check(dtype, boxes, scale=1.0):
    # The first node moves. All other boxes are fixed obstacles.
    x, y, w, h = torch.tensor(boxes, dtype=dtype).T.contiguous()
    return legality_check_cpp.forward(
        torch.cat((x, y)), w, h, torch.empty(0, dtype=dtype),
        torch.tensor([0], dtype=torch.int32), torch.zeros(len(x), dtype=torch.int32),
        10, 20, 50, 60, 2, 4, scale, len(x) - 1, 1,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("error, legal", [(-0.004, True), (0.004, True), (0.006, False)])
def test_alignment_uses_nearest_site_and_row(dtype, error, legal):
    assert check(dtype, [(12 + 2 * error, 24, 2, 4)]) == legal
    assert check(dtype, [(12, 24 + 4 * error, 2, 4)]) == legal


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grid_edges_and_database_unit_overlap(dtype):
    cell = (16, 24, 2, 4)
    assert check(dtype, [cell, (12, 24, 4.00001, 4)], scale=0.002)
    assert not check(dtype, [cell, (12, 24, 4.002, 4)], scale=0.002)
    assert not check(dtype, [cell, (16, 20, 2, 4.002)], scale=0.002)
    assert not check(dtype, [(8, 24, 2, 4)])


def test_nested_fixed_boxes_cannot_hide_the_outer_edge():
    fixed = [(10, 20, 16, 4), (12, 20, 2, 4), (16, 20, 2, 4)]
    assert not check(torch.float64, [(20, 20, 2, 4), *fixed])
    assert check(torch.float64, [(26, 20, 2, 4), *fixed])
