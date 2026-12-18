"""Exercise Abacus selection through the placement entry points."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from dreamplace.BasicPlace import BasicPlace
from dreamplace.ops.abacus_legalize import abacus_legalize_cpp


@pytest.fixture
def placement():
    db = SimpleNamespace(
        num_nodes=2, num_movable_nodes=2, num_terminals=0,
        num_terminal_NIs=0, num_filler_nodes=0, regions=[],
        xl=0, yl=0, xh=120, yh=32, site_width=1, row_height=1,
        num_bins_x=4, num_bins_y=4, scale_factor=1.0,
    )
    data = SimpleNamespace(
        node_size_x=torch.ones(2), node_size_y=torch.ones(2),
        num_pins_in_nodes=torch.ones(2), flat_region_boxes=torch.empty(0),
        flat_region_boxes_start=torch.tensor([0], dtype=torch.int32),
        node2fence_region_map=torch.full((2,), 2147483647, dtype=torch.int32),
        fp_info=db,
    )
    place = BasicPlace.__new__(BasicPlace)
    torch.nn.Module.__init__(place)
    place.data_collections = data
    place.params = SimpleNamespace(num_bins_x=4, num_bins_y=4)
    place.op_collections = SimpleNamespace(
        legality_check_op=place.build_legality_check(place.params, db, data, "cpu"),
        m2_soft_legalize_op=None,
    )
    return place, db, data


@pytest.mark.parametrize("checks", [(True,), (False, True)])
def test_disabled_after_successful_greedy_or_retry(placement, checks):
    place, db, data = placement
    place.params.abacus_legalize_flag = "0"
    check = Mock(side_effect=checks)
    place.op_collections.legality_check_op = check
    op = place.build_legalization(place.params, db, data, "cpu")
    pos = torch.tensor([10., 80., 1., 1.])
    with patch.object(abacus_legalize_cpp, "forward") as abacus:
        torch.testing.assert_close(op(pos), pos)
    assert check.call_count == len(checks)
    abacus.assert_not_called()


def test_disabled_even_when_padding_prefers_direct_abacus(placement):
    place, db, _ = placement
    place.params.abacus_legalize_flag = False
    pos = torch.tensor([10., 80., 1., 1.])
    with patch.object(abacus_legalize_cpp, "forward") as abacus:
        result, stats = place.run_adaptive_padding_legalization(
            db, pos, [1, 0], [1, 0], prefer_direct_abacus=True
        )
    # The padded width is three sites. Greedy snaps the padded left edge
    # to zero, then the physical cell recovers its one-site offset.
    torch.testing.assert_close(result, torch.tensor([1., 80., 1., 1.]))
    assert stats["used_count"] == 1 and stats["physical_legal"]
    abacus.assert_not_called()


@pytest.mark.parametrize("enabled", [0, 1])
def test_fence_regions_use_current_pass_and_respect_flag(placement, enabled):
    place, db, data = placement
    place.params.abacus_legalize_flag = enabled
    db.regions = [[0, 0, 60, 32]]
    db.filler_start_map = [0, 0, 0]
    data.node2fence_region_map[0] = 0
    data.virtual_macro_fence_region = [
        torch.tensor([[60., 0., 120., 32.]]), torch.tensor([[0., 0., 60., 32.]])
    ]
    data.flat_region_boxes = torch.tensor(db.regions, dtype=torch.float32).flatten()
    data.flat_region_boxes_start = torch.tensor([0, 1], dtype=torch.int32)
    place.op_collections.legality_check_op = place.build_legality_check(place.params, db, data, "cpu")
    op, _ = place.build_multi_fence_region_legalization(place.params, db, data, "cpu")
    with patch.object(abacus_legalize_cpp, "forward", wraps=abacus_legalize_cpp.forward) as abacus:
        for offset in (0, 5):
            pos = torch.tensor([10. + offset, 80. + offset, 1., 1.])
            torch.testing.assert_close(op(pos), pos)
    assert abacus.call_count == 4 * enabled


def test_fence_abacus_cannot_corrupt_greedy_fallback(placement):
    place, db, data = placement
    db.regions = [[0, 0, 60, 32]]

    def region_ops(*args):
        def greedy(pos):
            return pos.clone(), pos, pos

        def abacus(pos, initial, current):
            pos[0] = -1
            return pos

        return greedy, abacus

    place.build_fence_region_legalization = region_ops
    op, _ = place.build_multi_fence_region_legalization(place.params, db, data, "cpu")
    pos = torch.tensor([10., 80., 1., 1.])
    torch.testing.assert_close(op(pos), pos)
