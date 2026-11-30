"""Tests for StarTdp 1st+2nd-order detailed-placement guidance and C++ DP ops."""

import unittest
from types import SimpleNamespace

import torch
from dreamplace.flows.post_gp.detailed_place_star_tdp import (
    compute_detailed_place_star_tdp_guidance,
    compute_detailed_place_star_tdp_net_weights,
)
from dreamplace.flows.post_gp.detailed_place_timing import (
    evaluate_detailed_place_net_weights,
)
from dreamplace.ops.global_swap import global_swap
from dreamplace.ops.independent_set_matching import independent_set_matching
from dreamplace.ops.k_reorder import k_reorder
from dreamplace.ops.utility.star_pairs import (
    StarPairCSR,
    scale_star_pairs,
    unpack_star_pairs_for_cpp,
)


class _FakeCudaTensor:
    is_cuda = True


class TestDetailedPlaceStarTdp(unittest.TestCase):
    def test_star_tdp_net_weights_sensitivity_clock_zeroing_and_mode_validation(self):
        # 4 nets:
        #   net 0 (pins 0, 1): high sensitivity (B+=4.0, K=10.0)
        #   net 1 (pins 2, 3): low sensitivity (B+=0.5, K=1.0)
        #   net 2 (pins 4, 5): clock net (high raw grad, zeroed when zero_clock_net_weight=True)
        #   net 3 (pins 6, 7): zero adjoints -> stays unit weight 1.0
        flat_net2pin = torch.arange(8, dtype=torch.int32)
        starts = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32)
        grad_delay = torch.tensor([0.0, 10.0, 0.0, 1.0, 0.0, 50.0, 0.0, 0.0], dtype=torch.float32)
        grad_load = torch.tensor([4.0, 0.0, 0.5, 0.0, 20.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        pin_caps = torch.ones(8, dtype=torch.float32)

        weights, summary = compute_detailed_place_star_tdp_net_weights(
            grad_delay,
            grad_load,
            flat_net2pin,
            starts,
            pin_caps=pin_caps,
            r_unit=0.5,
            c_unit=0.25,
            wns=-100.0,
            max_weight=4.0,
            clock_net_ids=[2],
            zero_clock_net_weight=True,
        )
        self.assertEqual(summary["mode"], "star_tdp")
        self.assertEqual(summary["status"], "active")
        self.assertAlmostEqual(weights[0].item(), 4.0, places=5)
        self.assertGreater(weights[1].item(), 1.0)
        self.assertLess(weights[1].item(), weights[0].item())
        self.assertAlmostEqual(weights[2].item(), 0.0, places=5)
        self.assertAlmostEqual(weights[3].item(), 1.0, places=5)

        # Non-negative WNS returns unit weights (while still honoring zero_clock_net_weight)
        unit_w, unit_summary = compute_detailed_place_star_tdp_net_weights(
            grad_delay,
            grad_load,
            flat_net2pin,
            starts,
            pin_caps=pin_caps,
            wns=0.0,
            max_weight=4.0,
            clock_net_ids=[2],
            zero_clock_net_weight=True,
        )
        self.assertEqual(unit_summary["status"], "unit")
        self.assertEqual(unit_w.tolist(), [1.0, 1.0, 0.0, 1.0])

        # Unknown mode raises ValueError
        with self.assertRaises(ValueError):
            evaluate_detailed_place_net_weights(
                model=None,
                placedb=None,
                data_collections=None,
                op_collections=None,
                params=SimpleNamespace(
                    detailed_place_timing_weight_flag=1,
                    detailed_place_timing_weight_mode="invalid_mode",
                ),
                pos=torch.zeros(2),
            )

    def test_star_tdp_guidance_decomposition_base_caps_and_csr(self):
        # Net 0: pins [0(drv, node 0), 1(sink, node 1)] -> delay-only critical (B+=0, K_1=10)
        # Net 1: pins [2(drv, node 0), 3(sink, node 2)] -> cap-only critical (B+_2=5, K_3=0)
        # Net 2: pins [4(drv, node 3 fixed), 5(sink, node 1)] -> clock net (zeroed)
        flat_net2pin = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32)
        starts = torch.tensor([0, 2, 4, 6], dtype=torch.int32)
        net2driver = torch.tensor([0, 2, 4], dtype=torch.int32)
        pin2node = torch.tensor([0, 1, 0, 2, 3, 1], dtype=torch.int32)
        # Rise/fall split on pin 1: K_r=4 (C_r=1.5), K_f=6 (C_f=2.5) -> K=10, K*C_base=21.0
        grad_delay = torch.tensor([0.0, 10.0, 0.0, 0.0, 0.0, 50.0], dtype=torch.float32)
        grad_delay_cap = torch.tensor([0.0, 21.0, 0.0, 0.0, 0.0, 100.0], dtype=torch.float32)
        grad_load = torch.tensor([0.0, 0.0, 5.0, 0.0, 50.0, 0.0], dtype=torch.float32)

        weights, star_pairs, summary = compute_detailed_place_star_tdp_guidance(
            grad_delay_pin=grad_delay,
            grad_load_pin=grad_load,
            flat_net2pin_map=flat_net2pin,
            flat_net2pin_start_map=starts,
            net2driver_pin_map=net2driver,
            pin2node_map=pin2node,
            num_movable_nodes=3,
            grad_delay_cap_pin=grad_delay_cap,
            r_unit=0.5,
            c_unit=0.2,
            coordinate_to_um=5.0,  # 5 pos units per um -> um_per_pos = 0.2
            row_height=10.0,
            wns=-100.0,
            max_weight=4.0,
            clock_net_ids=[2],
            zero_clock_net_weight=True,
        )
        # Net 0 has B+=0, so w[0] stays 1.0 (resistive delay is purely in star_pairs)
        self.assertAlmostEqual(weights[0].item(), 1.0, places=5)
        self.assertGreater(weights[1].item(), 1.0)
        self.assertAlmostEqual(weights[2].item(), 0.0, places=5)
        self.assertEqual(summary["num_star_pairs"], 1)
        self.assertIsInstance(star_pairs, StarPairCSR)

        # Pair (pin 0 on node 0, pin 1 on node 1) -> 2 symmetric CSR entries
        self.assertEqual(star_pairs.node_start.tolist(), [0, 1, 2, 2])
        self.assertEqual(star_pairs.self_pin.tolist(), [0, 1])
        self.assertEqual(star_pairs.other_pin.tolist(), [1, 0])
        self.assertGreater(star_pairs.coeff_a[0].item(), 0.0)
        self.assertGreater(star_pairs.coeff_b[0].item(), 0.0)
        self.assertAlmostEqual(star_pairs.coeff_a[0].item(), star_pairs.coeff_a[1].item(), places=6)
        self.assertAlmostEqual(star_pairs.coeff_b[0].item(), star_pairs.coeff_b[1].item(), places=6)
        # Physical ratio b / a = (0.5 * c_u * K * um_per_pos) / (K*C_base)
        #                      = (0.5 * 0.2 * 10 * 0.2) / 21.0 = 0.2 / 21.0
        self.assertAlmostEqual(
            star_pairs.coeff_b[0].item() / star_pairs.coeff_a[0].item(),
            0.2 / 21.0,
            places=5,
        )

    def test_star_pair_csr_scaling_and_cuda_guard(self):
        csr = StarPairCSR(
            node_start=torch.tensor([0, 1], dtype=torch.int32),
            self_pin=torch.tensor([0], dtype=torch.int32),
            other_pin=torch.tensor([1], dtype=torch.int32),
            coeff_a=torch.tensor([2.5], dtype=torch.float32),
            coeff_b=torch.tensor([0.4], dtype=torch.float32),
        )
        scaled = scale_star_pairs(csr, scale_factor=0.25)
        self.assertIsInstance(scaled, StarPairCSR)
        self.assertAlmostEqual(scaled.coeff_a[0].item(), 2.5, places=6)
        self.assertAlmostEqual(scaled.coeff_b[0].item(), 0.1, places=6)

        with self.assertRaises(NotImplementedError):
            unpack_star_pairs_for_cpp(_FakeCudaTensor(), csr)

    def test_star_pairs_drive_k_reorder_global_swap_and_ism_inside_fixed_hpwl_bbox(self):
        # 6 movable cells (2 rows x 3 cells, width=10, row_height=10) and 2 fixed terminals:
        #   Row 0 (y=0):  node 0 (x=10), node 1 (x=20, critical sink), node 2 (x=30)
        #   Row 1 (y=10): node 3 (x=10), node 4 (x=20, critical sink), node 5 (x=30)
        #   Fixed:        node 6 (driver at x=0, y=20), node 7 (far sink at x=100, y=20)
        # Permuting cells among x={10, 20, 30} does NOT change ANY net's HPWL at all.
        dtype = torch.float32
        pos = torch.tensor(
            [
                10.0,
                20.0,
                30.0,
                10.0,
                20.0,
                30.0,
                0.0,
                100.0,
                0.0,
                0.0,
                0.0,
                10.0,
                10.0,
                10.0,
                20.0,
                20.0,
            ],
            dtype=dtype,
        )
        node_size_x = torch.tensor([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 1.0, 1.0], dtype=dtype)
        node_size_y = torch.tensor([10.0] * 8, dtype=dtype)
        flat_region_boxes = torch.empty(0, dtype=dtype)
        flat_region_boxes_start = torch.tensor([0], dtype=torch.int32)
        node2fence_region_map = torch.zeros(8, dtype=torch.int32)

        num_nets = 6
        num_pins = 3 * num_nets
        flat_net2pin_map = torch.arange(num_pins, dtype=torch.int32)
        flat_net2pin_start_map = torch.arange(0, num_pins + 1, 3, dtype=torch.int32)
        pin2net_map = torch.tensor(
            [i for i in range(num_nets) for _ in range(3)], dtype=torch.int32
        )
        pin2node_list = []
        node_pins = [[] for _ in range(8)]
        for i in range(num_nets):
            p_drv, p_mov, p_far = 3 * i, 3 * i + 1, 3 * i + 2
            pin2node_list.extend([6, i, 7])
            node_pins[6].append(p_drv)
            node_pins[i].append(p_mov)
            node_pins[7].append(p_far)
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

        common = dict(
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
            xh=2000.0,
            yh=30.0,
            site_width=1.0,
            row_height=10.0,
            num_bins_x=16,
            num_bins_y=16,
            num_movable_nodes=6,
            num_terminal_NIs=0,
            num_filler_nodes=0,
        )

        # Star pairs on nodes 1 (pin 4 -> pin 3) and 4 (pin 13 -> pin 12):
        # test both 1st-order only (a=3.0, b=0.0) and pure 2nd-order (a=0.0, b=0.1).
        star_pairs_1st = StarPairCSR(
            node_start=torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.int32),
            self_pin=torch.tensor([4, 13], dtype=torch.int32),
            other_pin=torch.tensor([3, 12], dtype=torch.int32),
            coeff_a=torch.tensor([3.0, 3.0], dtype=dtype),
            coeff_b=torch.tensor([0.0, 0.0], dtype=dtype),
        )
        star_pairs_2nd = StarPairCSR(
            node_start=torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.int32),
            self_pin=torch.tensor([4, 13], dtype=torch.int32),
            other_pin=torch.tensor([3, 12], dtype=torch.int32),
            coeff_a=torch.tensor([0.0, 0.0], dtype=dtype),
            coeff_b=torch.tensor([0.1, 0.1], dtype=dtype),
        )

        # 1. K-Reorder
        kr = k_reorder.KReorder(**common, K=4, max_iters=2)
        out_kr_plain = kr(pos.clone())
        self.assertGreater(out_kr_plain[1].item(), out_kr_plain[0].item())
        for sp in (star_pairs_1st, star_pairs_2nd):
            out_kr_star = kr(pos.clone(), star_pairs=sp)
            self.assertLessEqual(out_kr_star[1].item(), 10.0)
            self.assertLess(out_kr_star[1].item(), out_kr_star[0].item())

        # 2. Global Swap (concurrent + sequential)
        for algo in ("concurrent", "sequential"):
            gs = global_swap.GlobalSwap(**common, batch_size=32, max_iters=2, algorithm=algo)
            out_gs_plain = gs(pos.clone())
            self.assertAlmostEqual(out_gs_plain[1].item(), 20.0, places=4)
            for sp in (star_pairs_1st, star_pairs_2nd):
                out_gs_star = gs(pos.clone(), star_pairs=sp)
                self.assertAlmostEqual(out_gs_star[1].item(), 10.0, places=4)

        # 3. Independent Set Matching (concurrent + sequential)
        for algo in ("concurrent", "sequential"):
            ism = independent_set_matching.IndependentSetMatching(
                **common, batch_size=32, set_size=3, max_iters=4, algorithm=algo
            )
            out_ism_plain = ism(pos.clone())
            self.assertAlmostEqual(out_ism_plain[1].item(), 20.0, places=4)
            self.assertAlmostEqual(out_ism_plain[4].item(), 20.0, places=4)
            for sp in (star_pairs_1st, star_pairs_2nd):
                out_ism_star = ism(pos.clone(), star_pairs=sp)
                self.assertLess(min(out_ism_star[1].item(), out_ism_star[4].item()), 20.0)

    def test_ism_prevents_overshoot_on_long_star_pair_and_skips_zero_weight_clock(self):
        from dreamplace.ops.independent_set_matching import independent_set_matching

        dtype = torch.float64
        # Movable registers 0 (x=10) and 6 (x=90) separated by 80 > skip_threshold (~20.3),
        # with 5 dummy slots (x=30, 50 in row 0; x=10, 30, 50 in row 1) so 2 sets of size 3 form.
        # Net 0 (pins 0,1): critical pair (0 <-> 6); Net 1 (pins 2..8): 0-weight clock net on all 7.
        pos = torch.tensor(
            [10.0, 30.0, 50.0, 10.0, 30.0, 50.0, 90.0, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 0.0],
            dtype=dtype,
        )
        node_size_x = torch.full((7,), 5.0, dtype=dtype)
        node_size_y = torch.full((7,), 10.0, dtype=dtype)
        flat_net2pin_map = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32)
        flat_net2pin_start_map = torch.tensor([0, 2, 9], dtype=torch.int32)
        pin2net_map = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32)
        flat_node2pin_map = torch.tensor([0, 2, 3, 4, 5, 6, 7, 1, 8], dtype=torch.int32)
        flat_node2pin_start_map = torch.tensor([0, 2, 3, 4, 5, 6, 7, 9], dtype=torch.int32)
        pin2node_map = torch.tensor([0, 6, 0, 1, 2, 3, 4, 5, 6], dtype=torch.int32)
        pin_offset_x = torch.zeros(9, dtype=dtype)
        pin_offset_y = torch.zeros(9, dtype=dtype)
        net_mask = torch.ones(2, dtype=torch.uint8)
        net_weights = torch.tensor([1.0, 0.0], dtype=dtype)
        star_pairs = StarPairCSR(
            node_start=torch.tensor([0, 1, 1, 1, 1, 1, 1, 2], dtype=torch.int32),
            self_pin=torch.tensor([0, 1], dtype=torch.int32),
            other_pin=torch.tensor([1, 0], dtype=torch.int32),
            coeff_a=torch.tensor([3.0, 3.0], dtype=dtype),
            coeff_b=torch.tensor([0.1, 0.1], dtype=dtype),
        )
        for algo in ("concurrent", "sequential"):
            ism = independent_set_matching.IndependentSetMatching(
                node_size_x=node_size_x,
                node_size_y=node_size_y,
                flat_region_boxes=torch.zeros(0, dtype=dtype),
                flat_region_boxes_start=torch.zeros(1, dtype=torch.int32),
                node2fence_region_map=torch.zeros(7, dtype=torch.int32),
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
                xh=2000.0,
                yh=30.0,
                site_width=1.0,
                row_height=10.0,
                num_bins_x=16,
                num_bins_y=16,
                num_movable_nodes=7,
                num_terminal_NIs=0,
                num_filler_nodes=0,
                batch_size=16,
                set_size=3,
                max_iters=2,
                algorithm=algo,
            )
            out = ism(pos.clone(), net_weights=net_weights, star_pairs=star_pairs)
            new_dist = abs(out[0].item() - out[6].item()) + abs(out[7].item() - out[13].item())
            self.assertLess(new_dist, 80.0)


if __name__ == "__main__":
    unittest.main()
