import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from dreamplace.cell_padding import (
    cell_padding_report,
    record_cell_padding_reduction,
    record_requested_cell_padding,
)
from dreamplace.macroPlaceDB import (
    MAX_MOVABLE_UTILIZATION,
    MacroPlaceDB,
    compute_auto_bin_counts,
)


class CellPaddingGeometryTest(unittest.TestCase):
    def test_bm64_padded_area_selects_64_bins(self):
        self.assertEqual(
            compute_auto_bin_counts(978502, 11465, 0.913443, 1046, 1050),
            (64, 64),
        )

    def test_bins_follow_layout_aspect_ratio(self):
        self.assertEqual(compute_auto_bin_counts(10000, 1000, 0.5, 200, 100), (32, 16))
        self.assertEqual(compute_auto_bin_counts(10000, 1000, 0.5, 100, 200), (16, 32))

    def test_large_design_selects_512_below_1m_threshold(self):
        self.assertEqual(
            compute_auto_bin_counts(1000000, 1000000, 0.8, 1000, 1000),
            (512, 512),
        )

    def test_konder_padded_area_selects_512(self):
        self.assertEqual(
            compute_auto_bin_counts(6.91784e7, 844534, 0.367778, 14206, 14210),
            (512, 512),
        )

    def test_very_large_design_scales_to_1024_and_caps_at_2048(self):
        # ideal_bin_count = 2.0M -> 1024x1024
        self.assertEqual(
            compute_auto_bin_counts(1.0e6, 2_000_000, 1.0, 1000, 1000),
            (1024, 1024),
        )
        # ideal_bin_count = 5.0M -> 2048x2048
        self.assertEqual(
            compute_auto_bin_counts(1.0e6, 5_000_000, 1.0, 1000, 1000),
            (2048, 2048),
        )
        # ideal_bin_count = 25.0M -> capped at 2048x2048
        self.assertEqual(
            compute_auto_bin_counts(1.0e6, 25_000_000, 1.0, 1000, 1000),
            (2048, 2048),
        )

    def test_site_aligned_padding_updates_movable_geometry_and_pins(self):
        placedb = MacroPlaceDB(None)
        placedb.num_physical_nodes = 2
        placedb.num_terminals = 0
        placedb.num_terminal_NIs = 0
        placedb.movable_slice = slice(0, 2)
        placedb.fixed_slice = slice(2, 2)
        placedb.node_names = np.array([b"cell0", b"cell1"])
        placedb.node_size_x = np.array([10.0, 20.0])
        placedb.node_size_y = np.array([2.0, 2.0])
        placedb.node_x = np.array([0.0, 10.0])
        placedb.node_y = np.array([0.0, 0.0])
        placedb.pin_offset_x = np.array([1.0, 2.0])
        placedb.pin_offset_y = np.array([0.0, 0.0])
        placedb.pin2node_map = np.array([0, 1], dtype=np.int32)
        placedb.site_width = 2.0
        placedb.row_height = 2.0
        placedb.total_space_area = 2000.0
        params = SimpleNamespace(
            cell_padding_x=5.0,
            macro_only=False,
            macro_halo_x=0.0,
            macro_halo_y=0.0,
            macro_pin_halo_x=0.0,
            macro_pin_halo_y=0.0,
            bndry_padding_x=0.0,
            bndry_padding_y=0.0,
            result_dir=None,
        )
        unpadded_area = float(np.sum(placedb.node_size_x * placedb.node_size_y))

        placedb.update_macros(params)
        placedb._apply_cell_padding(params)

        self.assertEqual((params.cell_padding_x, placedb.cell_padding_x), (6.0, 6.0))
        self.assertEqual(
            cell_padding_report(params),
            {"requested_sites": 3, "effective_sites": 3, "reduced_by": []},
        )
        np.testing.assert_array_equal(placedb.node_size_x, [22.0, 32.0])
        np.testing.assert_array_equal(placedb.node_x, [-6.0, 4.0])
        np.testing.assert_array_equal(placedb.pin_offset_x, [7.0, 8.0])
        padded_area = float(np.sum(placedb.node_size_x * placedb.node_size_y))
        self.assertEqual(
            compute_auto_bin_counts(unpadded_area, 2, 0.5, 40, 40), (4, 4)
        )
        self.assertEqual(
            compute_auto_bin_counts(padded_area, 2, 0.5, 40, 40), (2, 2)
        )

    def test_padding_is_reduced_to_fit_placeable_area(self):
        placedb = MacroPlaceDB(None)
        placedb.num_physical_nodes = 2
        placedb.num_terminals = 0
        placedb.num_terminal_NIs = 0
        placedb.movable_slice = slice(0, 2)
        placedb.fixed_slice = slice(2, 2)
        placedb.node_size_x = np.array([10.0, 20.0])
        placedb.node_size_y = np.array([2.0, 2.0])
        placedb.node_x = np.array([0.0, 10.0])
        placedb.node_y = np.array([0.0, 0.0])
        placedb.pin_offset_x = np.array([1.0, 2.0])
        placedb.pin_offset_y = np.array([0.0, 0.0])
        placedb.pin2node_map = np.array([0, 1], dtype=np.int32)
        placedb.site_width = 1.0
        placedb.row_height = 2.0
        placedb.total_space_area = 100.0
        params = SimpleNamespace(
            cell_padding_x=20.0,
            macro_only=False,
            macro_halo_x=0.0,
            macro_halo_y=0.0,
            macro_pin_halo_x=0.0,
            macro_pin_halo_y=0.0,
            bndry_padding_x=0.0,
            bndry_padding_y=0.0,
        )

        placedb.update_macros(params)
        placedb._apply_cell_padding(params)

        self.assertEqual(params.cell_padding_x, 4.0)
        self.assertEqual(placedb.cell_padding_x, 4.0)
        self.assertEqual(
            cell_padding_report(params),
            {"requested_sites": 20, "effective_sites": 4, "reduced_by": ["utilization"]},
        )
        np.testing.assert_array_equal(placedb.node_size_x, [18.0, 28.0])
        np.testing.assert_array_equal(placedb.node_x, [-4.0, 6.0])
        np.testing.assert_array_equal(placedb.pin_offset_x, [5.0, 6.0])
        padded_area = float(np.sum(placedb.node_size_x * placedb.node_size_y))
        self.assertLessEqual(
            padded_area, MAX_MOVABLE_UTILIZATION * placedb.total_space_area
        )

    def test_single_side_padding_adds_right_reserve_without_shifting_origins_or_pins(self):
        import torch
        from dreamplace.cell_padding import recover_active_cell_padding

        placedb = MacroPlaceDB(None)
        placedb.num_physical_nodes = 2
        placedb.num_terminals = 0
        placedb.num_terminal_NIs = 0
        placedb.movable_slice = slice(0, 2)
        placedb.fixed_slice = slice(2, 2)
        placedb.node_size_x = np.array([10.0, 20.0])
        placedb.node_size_y = np.array([2.0, 2.0])
        placedb.node_x = np.array([0.0, 12.0])
        placedb.node_y = np.array([0.0, 0.0])
        placedb.pin_offset_x = np.array([1.0, 2.0])
        placedb.pin_offset_y = np.array([0.0, 0.0])
        placedb.pin2node_map = np.array([0, 1], dtype=np.int32)
        placedb.site_width = 2.0
        placedb.row_height = 2.0
        placedb.total_space_area = 90.0
        params = SimpleNamespace(
            cell_padding_x=0.0,
            cell_padding_sites=1,
            single_side_cell_padding_flag=1,
            macro_only=False,
            macro_halo_x=0.0,
            macro_halo_y=0.0,
            macro_pin_halo_x=0.0,
            macro_pin_halo_y=0.0,
            bndry_padding_x=0.0,
            bndry_padding_y=0.0,
        )

        placedb.update_macros(params)
        placedb._apply_cell_padding(params)

        self.assertEqual((params.cell_padding_x, placedb.cell_padding_x), (2.0, 2.0))
        np.testing.assert_array_equal(placedb.node_size_x, [12.0, 22.0])
        np.testing.assert_array_equal(placedb.node_x, [0.0, 12.0])
        np.testing.assert_array_equal(placedb.pin_offset_x, [1.0, 2.0])

        data_collections = SimpleNamespace(
            node_size_x=torch.tensor(placedb.node_size_x, dtype=torch.float64),
            pin_offset_x=torch.tensor(placedb.pin_offset_x, dtype=torch.float64),
        )
        pos = torch.tensor([0.0, 12.0, 0.0, 0.0], dtype=torch.float64)
        recovered = recover_active_cell_padding(params, placedb, data_collections, pos)
        self.assertEqual(recovered, 2.0)
        self.assertEqual(params.cell_padding_x, 0)
        np.testing.assert_array_equal(data_collections.node_size_x.numpy(), [10.0, 20.0])
        np.testing.assert_array_equal(data_collections.pin_offset_x.numpy(), [1.0, 2.0])
        np.testing.assert_array_equal(pos[:2].numpy(), [0.0, 12.0])

    def test_zero_padding_with_single_side_and_dp_flags_is_exact_noop(self):
        import torch
        from dreamplace.cell_padding import recover_active_cell_padding

        placedb = MacroPlaceDB(None)
        placedb.num_physical_nodes = 2
        placedb.num_terminals = 0
        placedb.num_terminal_NIs = 0
        placedb.movable_slice = slice(0, 2)
        placedb.fixed_slice = slice(2, 2)
        placedb.node_size_x = np.array([10.0, 20.0])
        placedb.node_size_y = np.array([2.0, 2.0])
        placedb.node_x = np.array([0.0, 10.0])
        placedb.node_y = np.array([0.0, 0.0])
        placedb.pin_offset_x = np.array([1.0, 2.0])
        placedb.pin_offset_y = np.array([0.0, 0.0])
        placedb.pin2node_map = np.array([0, 1], dtype=np.int32)
        placedb.site_width = 2.0
        placedb.row_height = 2.0
        placedb.total_space_area = 90.0
        params = SimpleNamespace(
            cell_padding_x=0.0,
            cell_padding_sites=0,
            single_side_cell_padding_flag=1,
            detailed_place_with_padding_flag=1,
            macro_only=False,
            macro_halo_x=0.0,
            macro_halo_y=0.0,
            macro_pin_halo_x=0.0,
            macro_pin_halo_y=0.0,
            bndry_padding_x=0.0,
            bndry_padding_y=0.0,
        )

        placedb.update_macros(params)
        placedb._apply_cell_padding(params)
        self.assertEqual((params.cell_padding_x, placedb.cell_padding_x), (0.0, 0.0))
        np.testing.assert_array_equal(placedb.node_size_x, [10.0, 20.0])
        np.testing.assert_array_equal(placedb.node_x, [0.0, 10.0])
        np.testing.assert_array_equal(placedb.pin_offset_x, [1.0, 2.0])

        data_collections = SimpleNamespace(
            node_size_x=torch.tensor(placedb.node_size_x, dtype=torch.float64),
            pin_offset_x=torch.tensor(placedb.pin_offset_x, dtype=torch.float64),
        )
        pos = torch.tensor([0.0, 10.0, 0.0, 0.0], dtype=torch.float64)
        self.assertEqual(
            recover_active_cell_padding(params, placedb, data_collections, pos), 0.0
        )
        np.testing.assert_array_equal(data_collections.node_size_x.numpy(), [10.0, 20.0])

    def test_step_down_padding_syncs_row_gaps_original_tensors_and_fp_info(self):
        import torch
        from dreamplace.cell_padding import set_active_cell_padding
        from dreamplace.row_gap_blockage import RowGapBlockages

        placedb = SimpleNamespace(
            num_movable_nodes=2,
            num_terminals=1,
            num_nodes=3,
            node_size_x=np.array([14.0, 24.0, 4.0]),
            node_size_y=np.array([2.0, 2.0, 2.0]),
            pin_offset_x=np.array([1.0, 2.0]),
            pin2node_map=np.array([0, 1], dtype=np.int32),
            cell_padding_x=4.0,
        )
        data_collections = SimpleNamespace(
            node_size_x=torch.tensor([14.0, 24.0, 4.0], dtype=torch.float64),
            node_size_y=torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64),
            original_node_size_x=torch.tensor([14.0, 24.0, 4.0], dtype=torch.float64),
            node_areas=torch.tensor([28.0, 48.0, 8.0], dtype=torch.float64),
            pin_offset_x=torch.tensor([1.0, 2.0], dtype=torch.float64),
            original_pin_offset_x=torch.tensor([1.0, 2.0], dtype=torch.float64),
            num_pins_in_nodes=torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64),
            node2fence_region_map=torch.tensor([0, 0, 0], dtype=torch.int32),
            fp_info=SimpleNamespace(cell_padding_x=4.0),
        )
        data_collections.row_gap_blockages = RowGapBlockages(
            np.array([[30.0, 0.0, 32.0, 2.0]]), placedb, data_collections
        )
        params = SimpleNamespace(cell_padding_x=4.0, single_side_cell_padding_flag=1)
        pos = torch.tensor([0.0, 14.0, 28.0, 0.0, 0.0, 0.0], dtype=torch.float64)

        removed_step1 = set_active_cell_padding(
            params, placedb, data_collections, pos, 2.0
        )
        self.assertEqual(removed_step1, 2.0)
        self.assertEqual(
            (params.cell_padding_x, placedb.cell_padding_x, data_collections.fp_info.cell_padding_x),
            (2.0, 2.0, 2.0),
        )
        np.testing.assert_array_equal(
            data_collections.row_gap_blockages.node_size_x[:2].numpy(), [12.0, 22.0]
        )

        removed_step2 = set_active_cell_padding(
            params, placedb, data_collections, pos, 0.0
        )
        self.assertEqual(removed_step2, 2.0)
        self.assertEqual(
            (params.cell_padding_x, placedb.cell_padding_x, data_collections.fp_info.cell_padding_x),
            (0, 0.0, 0.0),
        )
        np.testing.assert_array_equal(data_collections.node_size_x[:2].numpy(), [10.0, 20.0])
        np.testing.assert_array_equal(
            data_collections.original_node_size_x[:2].numpy(), [10.0, 20.0]
        )
        np.testing.assert_array_equal(data_collections.node_areas[:2].numpy(), [20.0, 40.0])
        np.testing.assert_array_equal(
            data_collections.row_gap_blockages.node_size_x[:2].numpy(), [10.0, 20.0]
        )
        np.testing.assert_array_equal(placedb.node_size_x[:2], [10.0, 20.0])

    def test_topology_refresh_baseline_preserves_sites_and_single_side_flag(self):
        placedb = MacroPlaceDB(None)
        params = SimpleNamespace(
            shift_factor=[0.0, 0.0],
            scale_factor=1.0,
            macro_halo_x=0.0,
            macro_halo_y=0.0,
            macro_pin_halo_x=0.0,
            macro_pin_halo_y=0.0,
            cell_padding_x=0.0,
            cell_padding_sites=2,
            single_side_cell_padding_flag=1,
            bndry_padding_x=0.0,
            bndry_padding_y=0.0,
            target_density=0.7,
            route_info_input=None,
            num_bins_x=64,
            num_bins_y=64,
            macro_place_flag=False,
        )
        placedb._capture_topology_refresh_param_baseline(params)
        params.cell_padding_x = 0
        params.cell_padding_sites = 0
        params.single_side_cell_padding_flag = 0
        placedb._restore_topology_refresh_params(params)
        self.assertEqual(
            (params.cell_padding_sites, params.single_side_cell_padding_flag),
            (2, 1),
        )

    def test_params_normalize_cell_padding_flags_and_reject_negative_sites(self):
        from dreamplace.Params import Params

        p = Params()
        p.fromJson(
            {
                "cell_padding_sites": "2",
                "single_side_cell_padding_flag": "true",
                "detailed_place_with_padding_flag": "0",
            }
        )
        self.assertEqual(
            (
                p.cell_padding_x,
                p.cell_padding_sites,
                p.single_side_cell_padding_flag,
                p.detailed_place_with_padding_flag,
            ),
            (0, 2, 1, 0),
        )
        with self.assertRaises(ValueError):
            Params().fromJson({"cell_padding_sites": -1})


class CellPaddingReportTest(unittest.TestCase):
    def test_a_run_without_padding_has_no_report(self):
        self.assertIsNone(cell_padding_report(SimpleNamespace(cell_padding_x=0)))
        # A stand-in that answers every attribute is not a report either.
        self.assertIsNone(cell_padding_report(mock.Mock()))

    def test_a_failed_legalization_lowers_the_effective_padding(self):
        params = SimpleNamespace()
        record_requested_cell_padding(params, 4.0, 2.0)

        record_cell_padding_reduction(params, 2.0, "legalization")
        record_cell_padding_reduction(params, 0.0, "legalization")

        self.assertEqual(
            cell_padding_report(params),
            {"requested_sites": 2, "effective_sites": 0, "reduced_by": ["legalization"]},
        )

    def test_both_causes_are_named_in_the_order_they_happened(self):
        params = SimpleNamespace()
        record_requested_cell_padding(params, 3.0, 1.0)

        record_cell_padding_reduction(params, 2.0, "utilization")
        record_cell_padding_reduction(params, 1.0, "legalization")

        self.assertEqual(
            cell_padding_report(params),
            {
                "requested_sites": 3,
                "effective_sites": 1,
                "reduced_by": ["utilization", "legalization"],
            },
        )

    def test_the_first_request_stands_and_padding_never_goes_back_up(self):
        params = SimpleNamespace()
        record_requested_cell_padding(params, 2.0, 1.0)
        record_cell_padding_reduction(params, 0.0, "legalization")

        # A database rebuilt later in the run applies the padding again.
        record_requested_cell_padding(params, 1.0, 1.0)
        record_cell_padding_reduction(params, 1.0, "utilization")

        self.assertEqual(
            cell_padding_report(params),
            {"requested_sites": 2, "effective_sites": 0, "reduced_by": ["legalization"]},
        )

    def test_a_reduction_without_a_request_is_ignored(self):
        params = SimpleNamespace()

        record_cell_padding_reduction(params, 0.0, "legalization")

        self.assertIsNone(cell_padding_report(params))

    def test_the_record_is_not_a_parameter(self):
        from dreamplace.Params import Params

        params = Params()
        record_requested_cell_padding(params, 1.0, 1.0)

        self.assertNotIn("_cell_padding_report", params.toJson())
        self.assertEqual(cell_padding_report(params)["requested_sites"], 1)


if __name__ == "__main__":
    unittest.main()
