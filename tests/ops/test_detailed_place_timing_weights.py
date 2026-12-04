import math
import unittest

import torch

from dreamplace.flows.post_gp.detailed_place_timing import (
    compute_detailed_place_net_weights,
    compute_detailed_place_node_max_disp,
    find_movable_clock_sink_nodes,
    find_movable_clock_tree_nodes,
)
from dreamplace.ops.global_swap import global_swap
from dreamplace.ops.independent_set_matching import independent_set_matching
from dreamplace.ops.k_reorder import k_reorder


def _build_two_cell_swap_problem(dtype=torch.float32):
    """Two movable cells (0, 1) and two fixed terminals (2 at x=0, 3 at x=100).

    Cell 0 starts at x=0, Cell 1 starts at x=10 (width=10, row_height=10).
    Nets:
      - net 0 (critical): Cell 0 -- Fixed R (x=100)
      - net 1, 2 (non-critical): Cell 0 -- Fixed L (x=0)
      - net 3 (critical): Cell 1 -- Fixed L (x=0)
      - net 4, 5 (non-critical): Cell 1 -- Fixed R (x=100)

    Note: Cell 0 and Cell 1 share NO nets, so they form an independent set!
    Unweighted: current total HPWL = (100+0+0) + (10+90+90) = 290,
                swapped total HPWL = (90+10+10) + (0+100+100) = 310 -> no swap.
    Weighted (w=10 on nets 0,3; w=1 on nets 1,2,4,5):
                current weighted HPWL = 10*100 + 0 + 10*10 + 180 = 1280,
                swapped weighted HPWL = 10*90 + 20 + 10*0 + 200 = 1120 -> swaps!
    """
    init_x = torch.tensor([0.0, 10.0, 0.0, 100.0], dtype=dtype)
    init_y = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=dtype)
    pos = torch.cat([init_x, init_y])

    node_size_x = torch.tensor([10.0, 10.0, 0.0, 0.0], dtype=dtype)
    node_size_y = torch.tensor([10.0, 10.0, 0.0, 0.0], dtype=dtype)

    # 6 two-pin nets => 12 pins:
    # net 0: (p0: n0, p1: n3)
    # net 1: (p2: n0, p3: n2)
    # net 2: (p4: n0, p5: n2)
    # net 3: (p6: n1, p7: n2)
    # net 4: (p8: n1, p9: n3)
    # net 5: (p10: n1, p11: n3)
    flat_net2pin_map = torch.arange(12, dtype=torch.int32)
    flat_net2pin_start_map = torch.tensor([0, 2, 4, 6, 8, 10, 12], dtype=torch.int32)
    pin2net_map = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=torch.int32)
    pin2node_map = torch.tensor([0, 3, 0, 2, 0, 2, 1, 2, 1, 3, 1, 3], dtype=torch.int32)

    flat_node2pin_map = torch.tensor([0, 2, 4, 6, 8, 10, 3, 5, 7, 1, 9, 11], dtype=torch.int32)
    flat_node2pin_start_map = torch.tensor([0, 3, 6, 9, 12], dtype=torch.int32)

    pin_offset_x = torch.zeros(12, dtype=dtype)
    pin_offset_y = torch.zeros(12, dtype=dtype)
    net_mask = torch.ones(6, dtype=torch.uint8)
    flat_region_boxes = torch.zeros(0, dtype=dtype)
    flat_region_boxes_start = torch.tensor([0], dtype=torch.int32)
    node2fence_region_map = torch.zeros(4, dtype=torch.int32)

    return dict(
        pos=pos,
        node_size_x=node_size_x,
        node_size_y=node_size_y,
        flat_region_boxes=flat_region_boxes,
        flat_region_boxes_start=flat_region_boxes_start,
        node2fence_region_map=node2fence_region_map,
        flat_net2pin_map=flat_net2pin_map,
        flat_net2pin_start_map=flat_net2pin_start_map,
        pin2net_map=pin2net_map,
        flat_node2pin_map=flat_node2pin_map,
        flat_node2pin_start_map=flat_node2pin_start_map,
        pin2node_map=pin2node_map,
        pin_offset_x=pin_offset_x,
        pin_offset_y=pin_offset_y,
        net_mask=net_mask,
        xl=0.0,
        yl=0.0,
        xh=100.0,
        yh=20.0,
        site_width=1.0,
        row_height=10.0,
        num_bins_x=2,
        num_bins_y=2,
        num_movable_nodes=2,
        num_terminal_NIs=0,
        num_filler_nodes=0,
    )


class TestDetailedPlaceTimingWeights(unittest.TestCase):
    def test_compute_weights_criticality_margin_and_filters(self):
        # 5 nets:
        # net 0: worst violating (-100, -40) -> min=-100 => crit=1.0 => w=10.0
        # net 1: violating (-50, +10) -> min=-50
        # net 2: near-critical positive (+2, +50) inside 5% margin (m=5) -> > 1.0
        # net 3: safe positive (+20, +30) -> w=1.0
        # net 4: unconstrained (+inf, 1e20) -> w=1.0
        pin_slack = torch.tensor(
            [-100.0, -40.0, -50.0, 10.0, 2.0, 50.0, 20.0, 30.0, float("inf"), 1e20],
            dtype=torch.float32,
        )
        flat_net2pin = torch.arange(10, dtype=torch.int32)
        starts = torch.tensor([0, 2, 4, 6, 8, 10], dtype=torch.int32)

        weights, summary = compute_detailed_place_net_weights(
            pin_slack,
            flat_net2pin,
            starts,
            wns=-100.0,
            max_weight=10.0,
            exponent=2.0,
            slack_margin_ratio=0.05,
        )
        self.assertEqual(summary["status"], "active")
        self.assertEqual(summary["num_negative_nets"], 2)
        self.assertEqual(summary["num_weighted_nets"], 3)
        self.assertAlmostEqual(weights[0].item(), 10.0, places=5)
        expected_c1 = (-50.0 - 5.0) / (-100.0 - 5.0)
        self.assertAlmostEqual(weights[1].item(), 1.0 + 9.0 * (expected_c1 ** 2), places=5)
        expected_c2 = (2.0 - 5.0) / (-100.0 - 5.0)
        self.assertAlmostEqual(weights[2].item(), 1.0 + 9.0 * (expected_c2 ** 2), places=5)
        self.assertGreater(weights[2].item(), 1.0)
        self.assertAlmostEqual(weights[3].item(), 1.0, places=6)
        self.assertAlmostEqual(weights[4].item(), 1.0, places=6)

    def test_compute_weights_nonnegative_wns_and_clock_zeroing(self):
        pin_slack = torch.tensor([5.0, 10.0, 20.0, 30.0], dtype=torch.float32)
        flat_net2pin = torch.arange(4, dtype=torch.int32)
        starts = torch.tensor([0, 2, 4], dtype=torch.int32)

        weights, summary = compute_detailed_place_net_weights(
            pin_slack,
            flat_net2pin,
            starts,
            wns=5.0,
            max_weight=10.0,
            clock_net_ids=[1],
            zero_clock_net_weight=True,
        )
        self.assertEqual(summary["status"], "unit")
        self.assertAlmostEqual(weights[0].item(), 1.0, places=6)
        self.assertAlmostEqual(weights[1].item(), 0.0, places=6)

    def test_k_reorder_respects_net_weights(self):
        prob = _build_two_cell_swap_problem()
        pos = prob.pop("pos")
        kr = k_reorder.KReorder(**prob, K=4, max_iters=2)

        out_unweighted = kr(pos.clone())
        self.assertAlmostEqual(out_unweighted[0].item(), 0.0, places=4)
        self.assertAlmostEqual(out_unweighted[1].item(), 10.0, places=4)

        weights = torch.tensor([10.0, 1.0, 1.0, 10.0, 1.0, 1.0], dtype=pos.dtype)
        out_weighted = kr(pos.clone(), net_weights=weights)
        # K-reorder includes right-hand whitespace on Cell 1 (space=90), so swapping
        # places Cell 1 at x=0 and Cell 0 at x=90 (right next to Fixed R at x=100).
        self.assertGreater(out_weighted[0].item(), out_weighted[1].item())
        self.assertAlmostEqual(out_weighted[1].item(), 0.0, places=4)
        self.assertAlmostEqual(out_weighted[0].item(), 90.0, places=4)

    def test_global_swap_concurrent_and_sequential_respect_net_weights(self):
        for algo in ("concurrent", "sequential"):
            prob = _build_two_cell_swap_problem()
            pos = prob.pop("pos")
            gs = global_swap.GlobalSwap(**prob, batch_size=32, max_iters=2, algorithm=algo)

            out_unweighted = gs(pos.clone())
            self.assertAlmostEqual(out_unweighted[0].item(), 0.0, places=4)
            self.assertAlmostEqual(out_unweighted[1].item(), 10.0, places=4)

            weights = torch.tensor([10.0, 1.0, 1.0, 10.0, 1.0, 1.0], dtype=pos.dtype)
            out_weighted = gs(pos.clone(), net_weights=weights)
            self.assertAlmostEqual(out_weighted[0].item(), 10.0, places=4)
            self.assertAlmostEqual(out_weighted[1].item(), 0.0, places=4)

    def test_independent_set_matching_respects_net_weights_and_large_scale(self):
        # 6 movable independent cells of equal width with set_size=3 -> 2 independent sets
        # (ISM concurrent requires >= 2 sets of size >= 3) plus 2 fixed pins L (node 6 at x=0)
        # and R (node 7 at x=2000).
        scale = 50000.0
        for algo in ("concurrent", "sequential"):
            dtype = torch.float64
            init_x = (
                torch.tensor([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 0.0, 2000.0], dtype=dtype)
                * scale
            )
            init_y = (
                torch.tensor([0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 0.0, 0.0], dtype=dtype)
                * scale
            )
            pos = torch.cat([init_x, init_y])

            node_size_x = (
                torch.tensor([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 0.0, 0.0], dtype=dtype)
                * scale
            )
            node_size_y = (
                torch.tensor([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 0.0, 0.0], dtype=dtype)
                * scale
            )

            # Row 0 (cells 0, 1, 2) and Row 1 (cells 3, 4, 5) mirror the same pattern:
            # cells 0,3: 1 critical net to R, 2 non-critical nets to L
            # cells 1,4: 1 critical net to L, 2 non-critical nets to R
            # cells 2,5: 1 non-critical net to L, 1 non-critical net to R (neutral)
            nets = [
                # row 0
                (0, 7, 10.0), (0, 6, 1.0), (0, 6, 1.0),
                (1, 6, 10.0), (1, 7, 1.0), (1, 7, 1.0),
                (2, 6, 1.0), (2, 7, 1.0),
                # row 1
                (3, 7, 10.0), (3, 6, 1.0), (3, 6, 1.0),
                (4, 6, 10.0), (4, 7, 1.0), (4, 7, 1.0),
                (5, 6, 1.0), (5, 7, 1.0),
            ]
            num_nets = len(nets)
            num_pins = 2 * num_nets
            flat_net2pin_map = torch.arange(num_pins, dtype=torch.int32)
            flat_net2pin_start_map = torch.arange(0, num_pins + 1, 2, dtype=torch.int32)
            pin2net_map = torch.tensor(
                [i for i in range(num_nets) for _ in range(2)], dtype=torch.int32
            )
            pin2node_list = []
            node_pins = [[] for _ in range(8)]
            for net_idx, (u, v, _) in enumerate(nets):
                p0, p1 = 2 * net_idx, 2 * net_idx + 1
                pin2node_list.extend([u, v])
                node_pins[u].append(p0)
                node_pins[v].append(p1)
            pin2node_map = torch.tensor(pin2node_list, dtype=torch.int32)
            flat_node2pin_list = []
            flat_node2pin_start = [0]
            for pins in node_pins:
                flat_node2pin_list.extend(pins)
                flat_node2pin_start.append(len(flat_node2pin_list))
            flat_node2pin_map = torch.tensor(flat_node2pin_list, dtype=torch.int32)
            flat_node2pin_start_map = torch.tensor(flat_node2pin_start, dtype=torch.int32)
            pin_offset_x = torch.zeros(num_pins, dtype=dtype)
            pin_offset_y = torch.zeros(num_pins, dtype=dtype)
            net_mask = torch.ones(num_nets, dtype=torch.uint8)
            weights = torch.tensor([w for _, _, w in nets], dtype=dtype)

            ism = independent_set_matching.IndependentSetMatching(
                node_size_x=node_size_x,
                node_size_y=node_size_y,
                flat_region_boxes=torch.zeros(0, dtype=dtype),
                flat_region_boxes_start=torch.tensor([0], dtype=torch.int32),
                node2fence_region_map=torch.zeros(8, dtype=torch.int32),
                flat_net2pin_map=flat_net2pin_map,
                flat_net2pin_start_map=flat_net2pin_start_map,
                pin2net_map=pin2net_map,
                flat_node2pin_map=flat_node2pin_map,
                flat_node2pin_start_map=flat_node2pin_start_map,
                pin2node_map=pin2node_map,
                pin_offset_x=pin_offset_x,
                pin_offset_y=pin_offset_y,
                net_mask=net_mask,
                xl=0.0,
                yl=0.0,
                xh=2000.0 * scale,
                yh=20.0 * scale,
                site_width=1.0 * scale,
                row_height=10.0 * scale,
                num_bins_x=16,
                num_bins_y=16,
                num_movable_nodes=6,
                num_terminal_NIs=0,
                num_filler_nodes=0,
                batch_size=32,
                set_size=3,
                max_iters=6,
                algorithm=algo,
            )

            out_unweighted = ism(pos.clone())
            # Unweighted keeps cells 0,3 left of cells 1,4
            self.assertLess(out_unweighted[0].item(), out_unweighted[1].item())

            out_weighted = ism(pos.clone(), net_weights=weights)
            # Weighted pulls at least one critical pair right/left to strictly reduce weighted HPWL
            def _weighted_hpwl(p):
                xs = p[:8]
                ys = p[8:]
                return sum(
                    w * (abs(xs[u].item() - xs[v].item()) + abs(ys[u].item() - ys[v].item()))
                    for u, v, w in nets
                )

            self.assertLess(_weighted_hpwl(out_weighted), _weighted_hpwl(pos))
            self.assertLess(_weighted_hpwl(out_weighted), _weighted_hpwl(out_unweighted))

            # Locking critical cells (node_max_disp = 0) prevents any move
            lock_all = torch.zeros(6, dtype=dtype)
            out_locked = ism(pos.clone(), net_weights=weights, node_max_disp=lock_all)
            self.assertTrue(torch.allclose(out_locked, pos))

    def test_node_max_disp_helper_and_k_reorder_global_swap_bounds(self):
        prob = _build_two_cell_swap_problem()
        pos = prob.pop("pos")
        weights = torch.tensor([10.0, 1.0, 1.0, 10.0, 1.0, 1.0], dtype=pos.dtype)

        # Helper marks cells incident to weighted nets and leaves non-critical cells unlimited
        partial_weights = torch.tensor([10.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=pos.dtype)
        max_disp, num_limited = compute_detailed_place_node_max_disp(
            partial_weights,
            prob["flat_node2pin_map"],
            prob["flat_node2pin_start_map"],
            prob["pin2net_map"],
            num_movable_nodes=2,
            row_height=10.0,
            critical_max_disp_rows=1.5,
            dtype=pos.dtype,
        )
        self.assertEqual(num_limited, 1)
        self.assertAlmostEqual(max_disp[0].item(), 15.0, places=5)
        self.assertLess(max_disp[1].item(), 0.0)

        # KReorder: swapping cell 0 (x=0 -> 90) requires disp=90; tight bound 5 blocks it
        kr = k_reorder.KReorder(**prob, K=4, max_iters=2)
        tight = torch.tensor([5.0, 5.0], dtype=pos.dtype)
        out_kr_tight = kr(pos.clone(), net_weights=weights, node_max_disp=tight)
        self.assertTrue(torch.allclose(out_kr_tight, pos))

        # GlobalSwap: swapping cell 0 <-> cell 1 requires disp=10; bound=5 blocks, bound=10 allows
        for algo in ("concurrent", "sequential"):
            gs = global_swap.GlobalSwap(**prob, batch_size=32, max_iters=2, algorithm=algo)
            out_gs_tight = gs(pos.clone(), net_weights=weights, node_max_disp=tight)
            self.assertTrue(torch.allclose(out_gs_tight, pos))
            allow = torch.tensor([10.0, 10.0], dtype=pos.dtype)
            out_gs_allow = gs(pos.clone(), net_weights=weights, node_max_disp=allow)
            self.assertAlmostEqual(out_gs_allow[0].item(), 10.0, places=4)
            self.assertAlmostEqual(out_gs_allow[1].item(), 0.0, places=4)

    def test_clock_tree_drivers_locked_while_registers_keep_data_disp_rules(self):
        # Movable nodes:
        #   0: root_buf (2 pins: in net 0 from fixed clk_port 5, out net 1)
        #   1: cluster_buf (2 pins: in net 1, out net 2)
        #   2: leaf_icg (3 pins: clk in net 2, en in net 5, gclk out net 3)
        #   3: dff_crit (3 pins: ck in net 3, d in net 4 [critical], q out net 6)
        #   4: dff_noncrit (2 pins: ck in net 3, q out net 6)
        # Fixed node:
        #   5: clk_port / io (drives net 0 and net 4, 5)
        node_pins = [
            [0, 1],        # node 0: root_buf
            [2, 3],        # node 1: cluster_buf
            [4, 5, 6],     # node 2: leaf_icg
            [7, 8, 9],     # node 3: dff_crit
            [10, 11],      # node 4: dff_noncrit
            [12, 13, 14],  # node 5: fixed port
        ]
        flat_node2pin = []
        starts = [0]
        pin2node = [0] * 15
        for nid, pins in enumerate(node_pins):
            flat_node2pin.extend(pins)
            starts.append(len(flat_node2pin))
            for p in pins:
                pin2node[p] = nid

        pin2net = torch.tensor(
            [
                0, 1,        # root_buf: net0 -> net1
                1, 2,        # cluster_buf: net1 -> net2
                2, 5, 3,     # leaf_icg: net2, net5 -> net3
                3, 4, 6,     # dff_crit: net3(ck), net4(d), net6(q)
                3, 6,        # dff_noncrit: net3(ck), net6(q)
                0, 4, 5,     # fixed: drives net0, net4, net5
            ],
            dtype=torch.int32,
        )
        # Driver pin of each of the 7 nets (0..6):
        net2driver = torch.tensor([12, 1, 3, 6, 13, 14, 9], dtype=torch.int32)

        # Even if only the leaf clock net (3) and gated clock input (2) were seeded
        # from STA clock_pins, upstream walk locks root_buf (0), cluster_buf (1), leaf_icg (2),
        # and does NOT lock dff_crit (3) or dff_noncrit (4).
        locked = find_movable_clock_tree_nodes(
            clock_net_ids=[2, 3],
            net2driver_pin_map=net2driver,
            pin2node_map=torch.tensor(pin2node, dtype=torch.int32),
            flat_node2pin_map=torch.tensor(flat_node2pin, dtype=torch.int32),
            flat_node2pin_start_map=torch.tensor(starts, dtype=torch.int32),
            pin2net_map=pin2net,
            num_movable_nodes=5,
        )
        self.assertEqual(locked, [0, 1, 2])

        # Also works when placeio_ecc masks clock-net entries in net2driver_pin_map to -1
        # and STA clock_net_names provides all propagated clock nets (0, 1, 2, 3):
        masked_driver = torch.tensor([-1, -1, -1, -1, 13, 14, 9], dtype=torch.int32)
        locked_masked = find_movable_clock_tree_nodes(
            clock_net_ids=[0, 1, 2, 3],
            net2driver_pin_map=masked_driver,
            pin2node_map=torch.tensor(pin2node, dtype=torch.int32),
            flat_node2pin_map=torch.tensor(flat_node2pin, dtype=torch.int32),
            flat_node2pin_start_map=torch.tensor(starts, dtype=torch.int32),
            pin2net_map=pin2net,
            num_movable_nodes=5,
        )
        self.assertEqual(locked_masked, [0, 1, 2])

        # Net 4 is critical (weight=8.0), others weight=1.0
        net_weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 8.0, 1.0, 1.0], dtype=torch.float32)
        max_disp, num_limited = compute_detailed_place_node_max_disp(
            net_weights=net_weights,
            flat_node2pin_map=torch.tensor(flat_node2pin, dtype=torch.int32),
            flat_node2pin_start_map=torch.tensor(starts, dtype=torch.int32),
            pin2net_map=pin2net,
            num_movable_nodes=5,
            row_height=10.0,
            critical_max_disp_rows=6.0,
            locked_node_ids=locked,
            dtype=torch.float32,
        )
        self.assertEqual(num_limited, 4)
        self.assertEqual(max_disp.tolist(), [0.0, 0.0, 0.0, 60.0, -1.0])

        # Role-based Post-CTS policy: CTS tree locked (0), registers bounded (140),
        # while pure combinational critical gates remain unlimited (-1).
        node_pins_with_comb = node_pins[:5] + [[15, 16], [12, 13, 14]]
        flat_n2p_c, starts_c = [], [0]
        for pins in node_pins_with_comb:
            flat_n2p_c.extend(pins)
            starts_c.append(len(flat_n2p_c))
        pin2net_c = torch.cat([pin2net, torch.tensor([4, 6], dtype=torch.int32)])
        seq_nodes = find_movable_clock_sink_nodes(
            clock_net_ids=[0, 1, 2, 3],
            flat_node2pin_map=torch.tensor(flat_n2p_c, dtype=torch.int32),
            flat_node2pin_start_map=torch.tensor(starts_c, dtype=torch.int32),
            pin2net_map=pin2net_c,
            num_movable_nodes=6,
            excluded_node_ids=locked,
        )
        self.assertEqual(seq_nodes, [3, 4])
        role_disp, role_limited = compute_detailed_place_node_max_disp(
            net_weights=net_weights,
            flat_node2pin_map=torch.tensor(flat_n2p_c, dtype=torch.int32),
            flat_node2pin_start_map=torch.tensor(starts_c, dtype=torch.int32),
            pin2net_map=pin2net_c,
            num_movable_nodes=6,
            row_height=10.0,
            critical_max_disp_rows=-1.0,
            sequential_node_ids=seq_nodes,
            sequential_max_disp_rows=14.0,
            locked_node_ids=locked,
            dtype=torch.float32,
        )
        self.assertEqual(role_limited, 5)
        self.assertEqual(role_disp.tolist(), [0.0, 0.0, 0.0, 140.0, 140.0, -1.0])


if __name__ == "__main__":
    unittest.main()
