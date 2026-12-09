"""FastEGR external FLUTE contract, placement integration, and live binding smoke tests."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from dreamplace.Params import Params
from dreamplace.flows.gp import l_shape_iteration
from dreamplace.ops.routability import fast_egr_adapter as adapter
from dreamplace.ops.routability.gpugr_context import invalidate_route_state
from dreamplace.ops.routability.l_shape_electric_potential import (
    compute_track_rho_components, create_l_shape_electric_potential,
)
from dreamplace.ops.routability.l_shape_routability import LShapeRoutabilityOp
from dreamplace.ops.routability.routability_controller import RoutabilityController
from dreamplace.placer_cli import _load_params_json


def _default_metrics(**overrides):
    base = dict(
        inflation_ovfl_max=0., inflation_ovfl_mean=0., inflation_ovfl_bin_ratio=0.,
        h_util_max=0., v_util_max=0., h_util_top1pct=0., v_util_top1pct=0.,
        elapsed_ms=1., num_overflow_nets=0, est_shorts=0.,
        outbox_detour_edge_count=0, gr_wirelength=0., gr_num_vias=0, prep_ms=0.,
    )
    base.update(overrides)
    return base


@pytest.fixture
def placement():
    params = NS(scale_factor=0.5, shift_factor=[100., 200.], cell_padding_x=2.,
                num_bins_x=2, num_bins_y=3, gpugr_bottom_routing_layer="M1",
                fast_egr_top_routing_layer="M2", num_threads=1)
    db = NS(xl=0., yl=0., xh=100., yh=200., num_bins_x=8, num_bins_y=8,
            num_movable_nodes=2, num_nodes=3, pin2net_map=np.array([0, 0, 1]),
            node_size_x=np.ones(3), node_size_y=np.ones(3), min_wire_widths=[1.],
            net_names=[b"data", b"clock"], clock_net_names=["clock", "alias"],
            net_name2id_map={b"alias": 2})
    topo = NS(newx=torch.tensor([2., 5., 7., 4.]), newy=torch.tensor([1., 3., 5., 2.]),
              net_steiner_start=torch.tensor([3, 4, 4]), flat_pin_from=torch.tensor([0, -1, 3]),
              flat_pin_to=torch.tensor([3, -1, 1]))
    pos = torch.tensor([0., 3., 9., 4., 5., 9.], dtype=torch.float64)
    return params, db, pos, topo


@pytest.fixture
def binding(monkeypatch):
    constructor = Mock()
    maps = {}
    for index, name in enumerate(("raw_capacity", "fix_usage", "mov_usage", "wire_demand", "via_demand")):
        for offset, axis in enumerate(("h", "v")):
            maps[name + "_" + axis] = np.full((2, 3), 2 * index + offset + 1, np.float32)
    constructor.return_value.refresh.return_value = dict(
        maps,
        inflation_overflow=np.zeros((2, 3), np.float32),
        metrics=_default_metrics(),
        hard_l_dir=np.array([0, -1, 1], np.int32),
        soft_l_prob=np.array([.8, -1, .2], np.float32),
    )
    monkeypatch.setitem(sys.modules, "ecc_py", NS(FastEgrSession=constructor))
    return constructor


def test_session_coordinates_grid_and_gating(placement, binding):
    params, db, pos, topo = placement
    result = adapter.prepare_l_shape_inputs_from_fast_egr(*placement)
    binding.assert_called_once_with(config_dict=dict(
        xl=100., yl=200., xh=300., yh=600., nx=2, ny=3, uniform_mode=True,
        num_threads=1, bottom_routing_layer="M1", top_routing_layer="M2",
        build_netlist_from_idb=False))
    args = binding.return_value.refresh.call_args.kwargs
    for key, expected in dict(node_x=[104, 110], node_y=[208, 210],
                              steiner_x=[104, 110, 114, 108], steiner_y=[202, 206, 210, 204],
                              edge_from=[0, -1, 3], edge_to=[3, -1, 1],
                              edge_net_id=[0, -1, 0], ignored_net_ids=[1, 2]).items():
        np.testing.assert_array_equal(args[key], expected)
        assert args[key].dtype == (np.int32 if key.startswith(("edge", "ignored")) else np.float32)
        assert args[key].flags.c_contiguous
    assert args["num_real_pins"] == 3
    assert args["config_dict"]["return_soft_l_prob"] is False
    assert "soft_l_prob" not in result
    assert result["hard_l_dir"].dtype == torch.int32 and result["hard_l_dir"].device.type == "cpu"
    assert result["supply_map"].shape == (2, 3)

    # Stopped congestion net weighting must skip requesting net_overflow from C++.
    params.fast_egr_congestion_net_weight_flag = 1
    params.soft_l_assignment = 1
    res_soft = adapter.prepare_l_shape_inputs_from_fast_egr(
        *placement, model=NS(_cong_net_weight_stopped=True, data_collections=None),
    )
    cfg2 = binding.return_value.refresh.call_args.kwargs["config_dict"]
    assert cfg2["return_soft_l_prob"] is True and res_soft["soft_l_prob"].dtype == pos.dtype
    assert "return_net_overflow" not in cfg2

    assert adapter.get_or_create_fast_egr_session(params, db, 2, 3) is db._fast_egr_session
    assert binding.call_count == 1
    adapter.get_or_create_fast_egr_session(params, db, 3, 2)
    assert binding.call_count == 2
    invalidate_route_state(db)
    assert not any(k.startswith("_fast_egr_") for k in vars(db))


def test_edge_net_ids():
    db = NS(pin2net_map=np.array([0, -1, 1]))
    topo = NS(net_steiner_start=torch.tensor([3, 4, 6]))
    ids = adapter.build_steiner_edge_net_ids(
        db, topo, np.array([0, 1, 5, 2, -1, 7, 0]), np.array([3, 4, 4, -1, 0, 2, 6]), 6, 3)
    np.testing.assert_array_equal(ids, [0, 1, 1, -1, -1, -1, -1])
    assert ids.dtype == np.int32
    topo.net_steiner_start[-1] = 7
    with pytest.raises(ValueError, match="net_steiner_start"):
        adapter.build_steiner_edge_net_ids(db, topo, np.array([]), np.array([]), 6, 3)


def test_inflation_reset(placement, binding):
    params, db, pos, topo = placement
    live = NS(node_size_x=torch.ones(3), node_size_y=torch.ones(3))

    def reset_requested(**kw):
        adapter.prepare_l_shape_inputs_from_fast_egr(*placement, model=NS(data_collections=live), **kw)
        return binding.return_value.refresh.call_args.kwargs["config_dict"]["reset_history"]

    assert not reset_requested()
    db.node_size_x[2] *= 2
    assert not reset_requested()
    db.node_size_y[:2] += [0.5, -0.5]
    assert reset_requested()
    assert not reset_requested()
    live.node_size_x[0] += 1
    assert reset_requested()
    assert reset_requested(reset_history=True)
    assert binding.call_count == 1


@pytest.mark.parametrize("alpha_mov,alpha_via", [(None, None), (0.0, 0.5), (0.5, 0.0)])
def test_usage_and_demand(placement, binding, alpha_mov, alpha_via):
    if alpha_mov is not None:
        placement[0].fast_egr_mov_usage_weight = alpha_mov
    if alpha_via is not None:
        placement[0].fast_egr_via_usage_weight = alpha_via
    inputs = adapter.prepare_l_shape_inputs_from_fast_egr(*placement)
    for axis, offset in (("h", 0), ("v", 1)):
        mov = (1.0 if alpha_mov is None else alpha_mov) * (5 + offset)
        via = (1.0 if alpha_via is None else alpha_via) * (9 + offset)
        for key, expected in dict(fix_usage_map=3 + offset + mov + via,
                                  demand_map=16 + 2 * offset, raw_wire_demand_map=7 + offset,
                                  supply_original=1 + offset).items():
            assert torch.all(inputs[key + "_" + axis] == expected)
            torch.testing.assert_close(inputs[key], inputs[key + "_h"] + inputs[key + "_v"])
    inputs["supply_map_h"].zero_()
    assert inputs["supply_original_h"].min() == 1


def test_macro_occupancy_clamping():
    db = NS(xl=0, yl=0, xh=2, yh=2, fixed_macro_idx=[0], fixed_macro_mask=[True],
            fixed_slice=slice(0, 1), node_x=[0], node_y=[0], node_size_x=[1], node_size_y=[1])
    capacity = torch.ones(2, 2)
    targets = dict(target_density=capacity, target_demand=capacity, supply_original=capacity,
                   fix_usage_map=capacity * 0.5)
    clamped = create_l_shape_electric_potential(
        db, 2, 2, clamp_initial_density_to_capacity=True, **targets)
    legacy = create_l_shape_electric_potential(db, 2, 2, **targets)
    assert clamped.macro_exclusion_stats["macro_exclusion_enabled"] and clamped.clamp_initial_density_to_capacity
    assert legacy.macro_source_map[0, 0] > 0
    rho_c = compute_track_rho_components(
        capacity * .25, capacity, capacity * 0.5, 1, clamped.macro_source_map,
        clamp_initial_density_to_capacity=True)
    rho_l = compute_track_rho_components(
        capacity * .25, capacity, capacity * 1.5, 1, legacy.macro_source_map,
        clamp_initial_density_to_capacity=False)
    assert rho_c["initial_density_tracks"][0, 0].item() == pytest.approx(1.0)
    assert rho_c["occupancy_tracks"][0, 0].item() == pytest.approx(1.25)
    assert rho_l["initial_density_tracks"][0, 0].item() > 1.5
    clamped(torch.tensor([.5, .5]), torch.ones(1), torch.ones(1))


def test_external_soft_prob_and_direction_resolver(placement, binding):
    params, db, pos, topo = placement
    op = LShapeRoutabilityOp(db, params, num_bins_x=2, num_bins_y=3, density_mode="rudy")
    op.set_external_soft_l_prob(torch.tensor([.8, -1, 1.2, .2, .5]))
    xy = torch.tensor([0., 1., 2.])
    u, v = torch.tensor([0, 1, 0, 1, -1]), torch.tensor([1, 2, 1, 1, 2])
    with patch.object(op, "_get_soft_l_scoring_maps", side_effect=AssertionError):
        weights = op._compute_soft_l_weights(xy, xy, u, v, torch.zeros_like(u))
    torch.testing.assert_close(weights, torch.tensor([[.8, .2], [.5, .5], [1., 0.], [1., 0.], [0., 0.]]))
    op._compute_soft_l_weights(xy, xy, u[:0], v[:0], v[:0])
    assert op.external_soft_l_prob is None

    op.set_external_soft_l_prob(torch.tensor([.8, .2, .5]), topology_generation=1)
    assert op._external_prob_for_edges(3, topology_generation=1) is not None
    assert op._external_prob_for_edges(3, topology_generation=2) is None
    assert op.external_soft_l_prob is None

    params.soft_l_assignment = 1
    topo.topology_generation = 7
    # Live pos and cached _fast_egr_last_pos populate node coordinates; absent pos omits them.
    resolver = adapter.FastEgrDirectionResolver(params, db, NS(l_shape_routability_op=op), pos=pos)
    dirs = resolver.resolve_l_directions(topo)
    assert dirs.tolist() == [0, -1, 1]
    refresh_kw = binding.return_value.refresh.call_args.kwargs
    np.testing.assert_array_equal(refresh_kw["node_x"], [104, 110])
    np.testing.assert_array_equal(refresh_kw["node_y"], [208, 210])
    assert refresh_kw["config_dict"]["update_history"] is False
    assert op._external_prob_for_edges(3, topology_generation=7) is not None

    resolver_no_pos = adapter.FastEgrDirectionResolver(params, db, NS(l_shape_routability_op=op))
    dirs_no_pos = resolver_no_pos.resolve_l_directions(topo)
    assert dirs_no_pos.tolist() == [0, -1, 1]
    assert "node_x" not in binding.return_value.refresh.call_args.kwargs

    db._fast_egr_last_pos = pos
    resolver_no_pos.resolve_l_directions(topo)
    np.testing.assert_array_equal(binding.return_value.refresh.call_args.kwargs["node_x"], [104, 110])


def test_initial_and_periodic_feedback(placement, binding):
    params, db, pos, topo = placement
    params.fast_egr_l_shape_flag = params.l_direction_use_gpugr = params.soft_l_assignment = 1
    params.l_shape_update_interval = 1
    tree = topo
    tree.topology_frozen = False
    tree.rebuild_tree = Mock()
    for attr in ("net_flat_topo_sort", "net_flat_topo_sort_start", "pin_fa", "flat_pin_to_start"):
        setattr(tree, attr, torch.empty(0, dtype=torch.int32))
    context = l_shape_iteration.LShapeIterationContext(NS(), NS(steiner_topo_op=tree, pin_pos_op=lambda p: p))
    model = Mock(enable_l_shape_routability=True, use_l_shape_routability=False, data_collections=None)
    metric = NS(overflow=[.2])
    with patch.object(l_shape_iteration, "plot_initial_state"), patch.object(
        l_shape_iteration, "plot_updated_state"
    ), patch.object(l_shape_iteration, "update_overflow"), patch.object(
        l_shape_iteration, "_resolve_l_directions_for_l_shape", side_effect=AssertionError
    ):
        for iteration in (0, 1):
            assert l_shape_iteration.update_iteration(context, params, db, model, pos, iteration, metric, Mock())
            model.use_l_shape_routability = True
            assert tree.edge_l_directions.tolist() == [0, -1, 1]
            probs, = model.l_shape_routability_op.set_external_soft_l_prob.call_args.args
            torch.testing.assert_close(probs, torch.tensor([.8, -1., .2], dtype=pos.dtype))
    assert model.l_shape_routability_op.set_external_soft_l_prob.call_count == 2
    assert binding.return_value.refresh.call_count == tree.rebuild_tree.call_count == 2


@pytest.fixture(scope="module")
def antenna_idb():
    ecc_py = pytest.importorskip("ecc_py")
    data = (Path(__file__).resolve().parents[3] / "ecc-tools/src/operation/iMJ/test"
            / "test_antenna_checker/data")
    if not data.is_dir():
        pytest.skip("Live IDB smoke test requires the ecc-tools antenna test LEF/DEF fixture")
    assert ecc_py.tech_lef_init(data / "tech.lef")
    assert ecc_py.lef_init([data / "cell.lef"])
    assert ecc_py.def_init(data / "design.def.in")
    return ecc_py


def test_live_fast_egr_l_shape_area_adjust_and_run_ert(placement, antenna_idb):
    params, db, pos, topo = placement
    params.soft_l_assignment = 1
    db.xh = db.yh = 15000
    topo.newx = torch.tensor([1000., 2000., 5000., 12000.])
    topo.newy = torch.tensor([1000., 3000., 6000., 14000.])
    result = adapter.prepare_l_shape_inputs_from_fast_egr(*placement)
    assert result["supply_map"].shape == (2, 3) and torch.isfinite(result["demand_map"]).all()
    assert result["hard_l_dir"].shape == result["soft_l_prob"].shape == (3,)
    assert result["soft_l_prob"][1] == result["hard_l_dir"][1] == -1
    assert result["metrics"]["total_diagonal_edges"] == 2
    db.node_size_x[0] *= 2
    assert adapter.prepare_l_shape_inputs_from_fast_egr(*placement)["metrics"]["history_reset_triggered"]

    # Retained FLUTE tree refreshes coordinates supplied to FastEGR without rebuilding.
    from dreamplace.ops.steiner_topo.steiner_topo import SteinerTopo

    tree = SteinerTopo(torch.arange(3, dtype=torch.int32), torch.tensor([0, 3], dtype=torch.int32),
                       deterministic_flag=True)
    pin_pos = torch.tensor([1000., 2000., 12000., 1000., 12000., 5000.])
    ops = NS(steiner_topo_op=tree, pin_pos_op=lambda p: p)
    context = l_shape_iteration.LShapeIterationContext(NS(), ops)
    l_shape_iteration.prepare_flute_topology(context, pin_pos, refresh_coordinates=True)
    tree.freeze_topology()
    original = tree.newx.clone()
    for prepared in (False, True):
        pin_pos += 100
        l_shape_iteration.prepare_flute_topology(
            l_shape_iteration.LShapeIterationContext(NS(), ops, prepared), pin_pos, refresh_coordinates=True)
        torch.testing.assert_close(tree.newx, original + 100)
        db.pin2net_map[:] = 0
        refresh = adapter.prepare_l_shape_inputs_from_fast_egr(params, db, pin_pos, tree)
        assert refresh["hard_l_dir"].numel() == tree.flat_pin_from.numel()
        original = tree.newx.clone()
    assert tree.rebuild_count == 1

    # Default area-adjust path (DIEAREA + exact_track_clearance=1) leaves L-shape history intact.
    l_shape_session = db._fast_egr_session
    db.flat_net2pin_map, db.flat_net2pin_start_map = [0, 1, 2], [0, 2, 3]
    db.pin2node_map = [0, 1, 2]
    db.num_routing_grids_x, db.num_routing_grids_y = 4, 5
    area_pin_pos = torch.cat((topo.newx[:3], topo.newy[:3]))
    op = adapter.FastEgrAreaAdjust(params, db, lambda p: area_pin_pos)
    utilization = op(pos)
    assert utilization.shape == (4, 5) and torch.isfinite(utilization).all() and (utilization >= 1).all()
    assert op.last_metrics["gr_wirelength"] > 0
    assert l_shape_session is db._fast_egr_session
    assert not adapter.prepare_l_shape_inputs_from_fast_egr(*placement)["metrics"]["history_reset_triggered"]

    # Standalone run_ert -stage fast_egr dispatch.
    assert antenna_idb.run_ert(config_dict={"-stage": "fast_egr", "num_threads": 1}) is True


def test_fast_egr_area_source():
    from dreamplace.ops.routability.enhanced_inflation_controller import get_area_adjust_flags

    params = NS(adjust_gpugr_area_flag=1, fast_egr_area_adjust_flag=0,
                modularity_inflation_flag=1, routability_opt_flag=1)
    assert not adapter.is_fast_egr_area_adjust_enabled(params)
    assert RoutabilityController.resolve_route_map_source(params) == "gpugr"
    params.fast_egr_area_adjust_flag = 1
    assert adapter.is_fast_egr_area_adjust_enabled(params)
    assert RoutabilityController.resolve_route_map_source(params) == "fast_egr"
    params.adjust_gpugr_area_flag = 0
    RoutabilityController.ensure_modularity_inflation_contract(params, "fast_egr")
    assert get_area_adjust_flags(params)["adjust_route_area_flag"]
    params.fast_egr_area_adjust_flag = 0
    assert not get_area_adjust_flags(params)["adjust_route_area_flag"]
    assert RoutabilityController.resolve_route_map_source(params) == "rudy"


@pytest.mark.parametrize("suffix,choices", [
    ("congestion_mode", ("max_hv", "max_hv_effective", "union")),
    ("grid_mode", ("placement", "route_grid")),
    ("bbox_mode", ("die", "core")),
])
def test_area_adjust_modes(suffix, choices):
    name = "fast_egr_area_adjust_" + suffix
    params = _load_params_json(None)
    assert params.fast_egr_area_adjust_flag == 0 and getattr(params, name) == choices[0]
    for choice in choices:
        params.fromJson({name: "  " + choice.upper() + " "})
        assert getattr(params, name) == choice
    for invalid in (None, "invalid", 2):
        with pytest.raises(ValueError, match=name):
            params.fromJson({name: invalid})


def test_area_adjust_grid(placement):
    params, db, _, _ = placement
    model = Mock()
    params.route_num_bins_x, params.route_num_bins_y = 5, 4
    for auto, enh_auto, mode, grid in (
        ("0", 0, "placement", (5, 4)),
        (1, 0, "placement", (2, 3)),
        (1, 0, "route_grid", (8, 16)),
        (0, 1, "placement", (2, 3)),
    ):
        params.auto_adjust_bins = auto
        params.enhanced_auto_adjust_bins = enh_auto
        params.fast_egr_area_adjust_grid_mode = mode
        for _ in range(2):
            assert adapter.sync_route_grid_for_fast_egr(params, db, model) == grid
            assert (db.num_routing_grids_x, db.num_routing_grids_y) == grid
            assert (params.route_num_bins_x, params.route_num_bins_y) == grid
        model.refresh_routability_operators.assert_called_once_with()
        model.reset_mock()


@pytest.mark.parametrize("cached", [True, False])
def test_area_adjust_pin_csr(placement, binding, cached):
    from dreamplace.ops.routability.route_map_utils import prepare_modularity_maps_from_fast_egr

    params, db, pos, _ = placement
    params.fast_egr_area_adjust_bbox_mode = "core"
    params.fast_egr_area_adjust_exact_track_clearance = 0
    if cached:
        adapter.prepare_l_shape_inputs_from_fast_egr(*placement)
        db.pin2node_map = np.array([0, 2, 1])
    params.route_num_bins_x, params.route_num_bins_y = (3, 2) if cached else (2, 3)
    grid = adapter.sync_route_grid_for_fast_egr(params, db)
    db.flat_net2pin_map, db.flat_net2pin_start_map = [1, 0, 2], [0, 2, 3]
    params.fast_egr_area_adjust_congestion_mode = "union"
    params.fast_egr_area_adjust_num_iters = 7
    result = binding.return_value.refresh.return_value
    overflow = np.arange(6, dtype=np.float32).reshape(2, 3)
    result.update(inflation_overflow=overflow, metrics=_default_metrics(
        inflation_ovfl_max=5., inflation_ovfl_mean=2.5, inflation_ovfl_bin_ratio=.8,
        h_util_max=6., v_util_max=4., h_util_top1pct=5., v_util_top1pct=3.,
        elapsed_ms=125., num_overflow_nets=1, est_shorts=2.,
        outbox_detour_edge_count=3, gr_wirelength=100., gr_num_vias=20, prep_ms=5.))

    def pin_pos(p):
        assert not torch.is_grad_enabled()
        return p + 1

    op = adapter.FastEgrAreaAdjust(params, db, pin_pos)
    utilization = op(pos)
    binding.assert_called_once()
    args = binding.return_value.refresh.call_args.kwargs
    assert set(args) == {"pin_x", "pin_y", "flat_net2pin", "flat_net2pin_start",
                         "ignored_net_ids", "pin_movable", "config_dict"}
    for key, expected in dict(pin_x=[102., 108., 120.], pin_y=[210., 212., 220.],
                              flat_net2pin=[1, 0, 2], flat_net2pin_start=[0, 2, 3],
                              ignored_net_ids=[1, 2]).items():
        np.testing.assert_array_equal(args[key], expected)
        assert args[key].flags.c_contiguous
        assert args[key].dtype == (np.float32 if key.startswith("pin_") else np.int32)
    if cached:
        np.testing.assert_array_equal(args["pin_movable"], [True, False, True])
    else:
        assert args["pin_movable"] is None
    config = args["config_dict"]
    assert config["update_history"] is False and config["reset_history"] is True
    assert config["compute_inflation_map"] is True and config["num_iters"] == 7
    assert config["inflation_congestion_mode"] == 2
    assert config["enable_macro_outbox_u"] is True and config["enable_congestion_z"] is True
    assert not any(config[k] for k in ("return_topology", "return_soft_l_prob", "return_hard_l_dir"))
    assert not any(
        k in config
        for k in ("hysteresis_delta", "steiner_match_max_dist_bins", "moved_ratio_reset_threshold", "cell_move_bin_threshold")
    )
    expected = [[.25, 1.75], [1.75, 3.25], [3.25, 4.75]] if cached else overflow
    torch.testing.assert_close(utilization, pos.new_tensor(expected) + 1)
    assert utilization.is_contiguous() and op.last_result is result
    assert op.last_metrics == dict(result["metrics"], gr_est_shorts=2., elapsed_sec=.125,
                                   congestion_mode="union", route_xsize=grid[0], route_ysize=grid[1])
    maps = prepare_modularity_maps_from_fast_egr(db, op, pos)
    values = dict(solver_demand_map=34, solver_capacity_map=3, local_demand_map=11,
                  global_demand_map=7, capacity_map=3)
    assert maps.keys() == values.keys()
    for name, value in values.items():
        torch.testing.assert_close(maps[name], pos.new_full(grid, value))


def test_area_adjust_session_isolation_and_die_clearance(placement, binding):
    params, db, pos, _ = placement
    adapter.prepare_l_shape_inputs_from_fast_egr(*placement)
    assert binding.call_count == 1
    l_shape_cfg = binding.call_args.kwargs["config_dict"]
    assert "xl" in l_shape_cfg and "exact_track_clearance" not in l_shape_cfg

    # Default area-adjust uses DIEAREA + exact_track_clearance=1 in its own cached session.
    db.num_routing_grids_x, db.num_routing_grids_y = 4, 4
    db.flat_net2pin_map, db.flat_net2pin_start_map = [0, 1, 2], [0, 2, 3]
    binding.return_value.refresh.return_value["inflation_overflow"] = np.zeros((4, 4), np.float32)
    op = adapter.FastEgrAreaAdjust(params, db, lambda p: p)
    op(pos)
    op(pos)
    assert binding.call_count == 2
    area_session = db._fast_egr_area_adjust_session
    area_cfg = binding.call_args.kwargs["config_dict"]
    assert area_cfg["uniform_mode"] is True and area_cfg["nx"] == 4 and area_cfg["ny"] == 4
    assert area_cfg["exact_track_clearance"] is True and not any(k in area_cfg for k in ("xl", "yl", "xh", "yh"))

    # Rebuilding L-shape for a different grid must NOT wipe area-adjust's cached session.
    adapter.get_or_create_fast_egr_session(params, db, 5, 5)
    assert binding.call_count == 3 and db._fast_egr_area_adjust_session is area_session

    # Core-mode area-adjust sharing L-shape must NOT reuse it after topology_generation changes.
    params.fast_egr_area_adjust_bbox_mode = "core"
    params.fast_egr_area_adjust_exact_track_clearance = 0
    db.topology_generation = 1
    adapter.get_or_create_fast_egr_area_adjust_session(params, db, 4, 4)
    assert binding.call_count == 4
    adapter.invalidate_fast_egr_state(db)
    assert not hasattr(db, "_fast_egr_area_adjust_session")


@pytest.mark.parametrize("pin_pos", [torch.zeros(3, 2), torch.zeros(5), torch.zeros(4)])
def test_area_adjust_checks_live_pin_shape(placement, binding, pin_pos):
    params, db, pos, _ = placement
    db.num_pins = 3
    adapter.sync_route_grid_for_fast_egr(params, db)
    op = adapter.FastEgrAreaAdjust(params, db, lambda p: pin_pos)
    with pytest.raises(ValueError, match=r"2 \* num_pins"):
        op(pos)
    binding.return_value.refresh.assert_not_called()


def test_validate_fast_egr_params_and_string_flags():
    from dreamplace.ops.steiner_topo.ggr_l_shape_topology import validate_ggr_l_shape_topology_params

    params = Params()
    params.fromJson({
        "fast_egr_area_adjust_flag": "false",
        "fast_egr_l_shape_flag": "false",
        "place_io_engine": "openroad",
    })
    assert params.fast_egr_area_adjust_flag == 0 and params.fast_egr_l_shape_flag == 0
    adapter.validate_fast_egr_params(params)

    params.fromCmdLine(["--fast_egr_area_adjust_flag=true", "--fast_egr_l_shape_flag=false"])
    assert params.fast_egr_area_adjust_flag == 1 and params.fast_egr_l_shape_flag == 0
    with pytest.raises(RuntimeError, match="place_io_engine='ecc'"):
        adapter.validate_fast_egr_params(params)

    conflict = Params()
    conflict.fromJson({
        "place_io_engine": "ecc",
        "l_shape_routability_flag": 1,
        "l_shape_use_ggr_topology": 1,
        "l_direction_use_gpugr": 1,
        "fast_egr_l_shape_flag": 1,
    })
    assert conflict.l_shape_update_interval == 30
    with pytest.raises(RuntimeError, match="incompatible"):
        adapter.validate_fast_egr_params(conflict)
    with pytest.raises(RuntimeError, match="incompatible"):
        validate_ggr_l_shape_topology_params(conflict)


def test_project_xy_map_die_to_core_and_modularity(placement, binding):
    from dreamplace.ops.routability.route_map_utils import (
        prepare_modularity_maps_from_fast_egr, project_xy_map,
    )

    die_map = torch.zeros((4, 4), dtype=torch.float32)
    die_map[1, 1], die_map[2, 2], die_map[0, 0] = 2.0, 6.0, 99.0
    core_map = project_xy_map(die_map, (0., 0., 100., 100.), (25., 25., 75., 75.), 2, 2)
    torch.testing.assert_close(core_map, torch.tensor([[2.0, 0.0], [0.0, 6.0]]))

    params, db, pos, _ = placement
    params.scale_factor, params.shift_factor = 1.0, [0.0, 0.0]
    db.xl = db.yl = 25.0
    db.xh = db.yh = 75.0
    db.num_routing_grids_x = db.num_routing_grids_y = 2
    db.flat_net2pin_map, db.flat_net2pin_start_map = [0, 1, 2], [0, 2, 3]
    binding.return_value.get_grid_info.return_value = dict(xl=0., yl=0., xh=100., yh=100., nx=4, ny=4)
    zeros = np.zeros((4, 4), np.float32)
    binding.return_value.refresh.return_value.update(
        inflation_overflow=die_map.numpy(),
        raw_capacity_h=np.full((4, 4), 4.0, np.float32), raw_capacity_v=np.full((4, 4), 4.0, np.float32),
        wire_demand_h=die_map.numpy(), wire_demand_v=zeros, via_demand_h=zeros, via_demand_v=zeros,
        mov_usage_h=zeros, mov_usage_v=zeros, fix_usage_h=zeros, fix_usage_v=zeros,
    )
    op = adapter.FastEgrAreaAdjust(params, db, lambda p: p)
    util = op(pos)
    torch.testing.assert_close(util, torch.tensor([[3.0, 1.0], [1.0, 7.0]], dtype=pos.dtype))
    mod_maps = prepare_modularity_maps_from_fast_egr(db, op, pos, eps="1e-6")
    torch.testing.assert_close(mod_maps["solver_demand_map"], torch.tensor([[2.0, 0.0], [0.0, 6.0]], dtype=pos.dtype))
    db.num_routing_grids_x = 0
    with pytest.raises(RuntimeError, match="positive routing grid"):
        prepare_modularity_maps_from_fast_egr(db, op, pos)


def test_directional_wa_wirelength_exact_grad():
    from dreamplace.ops.weighted_average_wirelength.weighted_average_wirelength import (
        WeightedAverageWirelength,
    )

    torch.manual_seed(7)
    flat_netpin = torch.tensor([0, 1, 2, 3, 4, 5, 6], dtype=torch.int32)
    netpin_start = torch.tensor([0, 2, 5, 7], dtype=torch.int32)
    pin2net_map = torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.int32)
    net_weights = torch.tensor([1.0, 1.5, 0.8], dtype=torch.float64)
    net_mask = torch.tensor([1, 1, 1], dtype=torch.uint8)
    pin_mask = torch.tensor([0, 0, 0, 0, 0, 0, 0], dtype=torch.uint8)
    gamma = torch.tensor(2.0, dtype=torch.float64)
    pos = torch.randn(14, dtype=torch.float64, requires_grad=True)

    wx = torch.tensor([1.2, 2.1, 0.9], dtype=torch.float64)
    wy = torch.tensor([0.95, 1.35, 1.85], dtype=torch.float64)
    op = WeightedAverageWirelength(
        flat_netpin, netpin_start, pin2net_map, net_weights, net_mask, pin_mask, gamma, algorithm="merged"
    )
    assert op(pos).isfinite()
    op.cong_net_weights_x, op.cong_net_weights_y = wx, wy
    wl_dir = op(pos)
    grad_auto = torch.autograd.grad(wl_dir, pos)[0]

    inv_g = 1.0 / gamma
    ref = 0.0
    for n in range(3):
        idx = flat_netpin[netpin_start[n] : netpin_start[n + 1]].long()
        px, py = pos[idx], pos[7 + idx]
        wa_x = (px * torch.exp((px - px.max()) * inv_g)).sum() / torch.exp((px - px.max()) * inv_g).sum() - (
            px * torch.exp((px.min() - px) * inv_g)
        ).sum() / torch.exp((px.min() - px) * inv_g).sum()
        wa_y = (py * torch.exp((py - py.max()) * inv_g)).sum() / torch.exp((py - py.max()) * inv_g).sum() - (
            py * torch.exp((py.min() - py) * inv_g)
        ).sum() / torch.exp((py.min() - py) * inv_g).sum()
        ref = ref + net_weights[n] * (wx[n] * wa_x + wy[n] * wa_y)
    grad_ref = torch.autograd.grad(ref, pos)[0]

    assert float((wl_dir - ref).detach().abs()) < 1e-12
    assert float((grad_auto - grad_ref).abs().max()) < 1e-12


def test_fast_egr_congestion_net_weights_normalized_and_gated(placement, binding):
    from dreamplace.PlaceObj import PlaceObj

    wl_op = NS(cong_net_weights_x=None, cong_net_weights_y=None)
    fake_model = NS(
        params=NS(
            fast_egr_congestion_net_weight_flag=1, fast_egr_congestion_net_weight_directional=1,
            fast_egr_congestion_net_weight_normalize=1, fast_egr_congestion_net_weight_alpha=0.5,
            fast_egr_congestion_net_weight_max=2.0, fast_egr_congestion_net_weight_beta=1.0,
            fast_egr_congestion_net_weight_start_overflow=0.22,
        ),
        placedb=NS(num_nets=4),
        data_collections=NS(
            net_weights=torch.ones(4, dtype=torch.float32),
            net_mask_ignore_large_degrees=torch.tensor([1, 1, 1, 0], dtype=torch.uint8),
        ),
        wirelength_for_pin_op=wl_op,
    )
    PlaceObj.update_congestion_net_weights(fake_model, [2.0, 0.0, 0.0, 5.0], [0.0, 3.0, 0.0, 5.0], current_overflow=0.28)
    assert wl_op.cong_net_weights_x is None and wl_op.cong_net_weights_y is None

    PlaceObj.update_congestion_net_weights(
        fake_model, [2.0, 0.0, float("nan"), 9.0], [0.0, 3.0, 0.0, 9.0], current_overflow=0.18
    )
    wx, wy = wl_op.cong_net_weights_x, wl_op.cong_net_weights_y
    assert torch.isfinite(wx).all() and torch.isfinite(wy).all()
    assert abs(float(wx[:3].mean()) - 1.0) < 1e-5 and abs(float(wy[:3].mean()) - 1.0) < 1e-5
    assert float(wx[0]) > float(wx[1]) and float(wy[1]) > float(wy[0])
    assert abs(float(wx[3]) - 1.0) < 1e-5 and abs(float(wy[3]) - 1.0) < 1e-5

    PlaceObj.relax_congestion_net_weights(fake_model, 0.5)
    assert abs((float(wl_op.cong_net_weights_x[0]) - 1.0) - 0.5 * (float(wx[0]) - 1.0)) < 1e-5
    PlaceObj.relax_congestion_net_weights(fake_model, 0.0)
    assert wl_op.cong_net_weights_x is None and wl_op.cong_net_weights_y is None
    PlaceObj.update_congestion_net_weights(fake_model, [2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], current_overflow=0.12)
    assert wl_op.cong_net_weights_x is None and wl_op.cong_net_weights_y is None

    # High-utilization guard (> 0.90) skips cleanly in both PlaceObj and FastEGR adapter.
    fake_model._cong_net_weight_stopped = False
    fake_model.placedb.total_movable_node_area, fake_model.placedb.total_space_area = 94.3, 100.0
    fake_model.params.fast_egr_congestion_net_weight_max_utilization = 0.90
    PlaceObj.update_congestion_net_weights(
        fake_model, [5.0, 2.0, 1.0, 0.0], [0.0, 3.0, 0.0, 0.0], current_overflow=0.18
    )
    assert wl_op.cong_net_weights_x is None and fake_model._cong_net_weight_stopped is True

    params, db, pos, topo = placement
    params.fast_egr_congestion_net_weight_flag = 1
    params.fast_egr_congestion_net_weight_max_utilization = 0.90
    db.total_movable_node_area, db.total_space_area = 94.3, 100.0
    adapter_model = NS(_cong_net_weight_stopped=False, data_collections=None)
    adapter.prepare_l_shape_inputs_from_fast_egr(params, db, pos, topo, model=adapter_model)
    assert adapter_model._cong_net_weight_stopped is True
    assert "return_net_overflow" not in binding.return_value.refresh.call_args.kwargs["config_dict"]


def test_cell_padding_three_tier_stepdown():
    from dreamplace.macroPlaceDB import MacroPlaceDB

    def run_case(placeable_area, max_u, ss_u):
        db = NS(
            site_width=1.0, num_movable_nodes=10,
            node_size_x=np.full(10, 8.0, dtype=np.float64), node_size_y=np.full(10, 1.0, dtype=np.float64),
            node_x=np.arange(10, dtype=np.float64) * 10.0, pin2node_map=np.arange(10, dtype=np.int32),
            pin_offset_x=np.full(10, 4.0, dtype=np.float64), total_space_area=placeable_area,
            crop_to_site=lambda val, axis, mode="down": float(int(np.floor(val))),
        )
        params = NS(
            cell_padding_sites=1, cell_padding_x=0.0, single_side_cell_padding_flag=0,
            cell_padding_max_utilization=max_u, cell_padding_single_side_max_utilization=ss_u,
        )
        MacroPlaceDB._apply_cell_padding(db, params)
        return params, db

    for area, exp_sites, exp_ss, exp_w, exp_pin in (
        (120.0, 1, 0, 10.0, 5.0),
        (105.0, 1, 1, 9.0, 4.0),
        (98.0, 0, 0, 8.0, 4.0),
    ):
        p, db = run_case(area, 0.88, 0.90)
        assert p.cell_padding_sites == exp_sites and p.single_side_cell_padding_flag == exp_ss
        assert np.allclose(db.node_size_x, exp_w) and np.allclose(db.pin_offset_x, exp_pin)


@pytest.mark.parametrize("cfg,expected", [
    # Non-ECC configs keep FastEGR and 3-tier cell padding off with update interval 30.
    ({"l_shape_routability_flag": 1}, dict(fast_egr_l_shape_flag=0, fast_egr_area_adjust_flag=0,
                                           l_shape_update_interval=30,
                                           cell_padding_max_utilization=0.0,
                                           cell_padding_single_side_max_utilization=0.0)),
    ({"place_io_engine": "openroad", "routability_opt_flag": 1},
     dict(fast_egr_l_shape_flag=0, fast_egr_area_adjust_flag=0,
          fast_egr_congestion_net_weight_flag=0, cell_padding_max_utilization=0.0,
          cell_padding_single_side_max_utilization=0.0)),
    # Standalone legalize-only and non-routability ECC configs keep FastEGR/3-tier caps off.
    ({"place_io_engine": "ecc", "global_place_flag": 0, "legalize_flag": 1, "routability_opt_flag": 1},
     dict(fast_egr_l_shape_flag=0, fast_egr_area_adjust_flag=0,
          cell_padding_max_utilization=0.0, cell_padding_single_side_max_utilization=0.0)),
    ({"place_io_engine": "ecc", "global_place_flag": 1, "legalize_flag": 1, "routability_opt_flag": 0},
     dict(cell_padding_max_utilization=0.0, cell_padding_single_side_max_utilization=0.0)),
    # Explicit FastEGR L-shape enables directional NW & interval=15 (explicit overrides preserved).
    ({"place_io_engine": "ecc", "l_shape_routability_flag": 1, "fast_egr_l_shape_flag": 1},
     dict(l_shape_use_ggr_topology=0, l_shape_capacity_al_enable=0, l_shape_update_interval=15,
          fast_egr_congestion_net_weight_flag=1)),
    ({"place_io_engine": "ecc", "l_shape_routability_flag": 1, "fast_egr_l_shape_flag": 1,
      "l_shape_update_interval": 30, "fast_egr_congestion_net_weight_flag": 0},
     dict(l_shape_update_interval=30, fast_egr_congestion_net_weight_flag=0)),
    ({"place_io_engine": "ecc", "fast_egr_l_shape_flag": 1, "fast_egr_congestion_net_weight_alpha": 0.15},
     dict(fast_egr_congestion_net_weight_alpha=0.15, fast_egr_congestion_net_weight_min_span_bins=3)),
    # Zero-override ECC placement defaults to full FastEGR GP pipeline + 3-tier cell padding.
    ({"place_io_engine": "ecc", "routability_opt_flag": 1, "l_shape_routability_flag": 1,
      "adjust_gpugr_area_flag": 1, "l_direction_use_gpugr": 1, "legalize_flag": 1},
     dict(fast_egr_l_shape_flag=1, fast_egr_area_adjust_flag=1, l_shape_update_interval=15,
          l_shape_use_ggr_topology=0, fast_egr_congestion_net_weight_flag=1,
          fast_egr_congestion_net_weight_max_utilization=0.9,
          cell_padding_max_utilization=0.88, cell_padding_single_side_max_utilization=0.90)),
    # Explicit ECC opt-out disables FastEGR and restores default update interval.
    ({"place_io_engine": "ecc", "routability_opt_flag": 1, "l_shape_routability_flag": 1,
      "adjust_gpugr_area_flag": 1, "fast_egr_l_shape_flag": 0, "fast_egr_area_adjust_flag": 0},
     dict(fast_egr_l_shape_flag=0, fast_egr_area_adjust_flag=0,
          fast_egr_congestion_net_weight_flag=0, l_shape_update_interval=30)),
    # Explicit opt-out on ECC routability GP or explicit opt-in on legalize-only are both preserved.
    ({"place_io_engine": "ecc", "routability_opt_flag": 1, "global_place_flag": 1,
      "cell_padding_max_utilization": 0.0, "cell_padding_single_side_max_utilization": 0.0},
     dict(cell_padding_max_utilization=0.0, cell_padding_single_side_max_utilization=0.0)),
    ({"place_io_engine": "ecc", "global_place_flag": 0, "legalize_flag": 1,
      "cell_padding_max_utilization": 0.85, "cell_padding_single_side_max_utilization": 0.92},
     dict(cell_padding_max_utilization=0.85, cell_padding_single_side_max_utilization=0.92)),
    # Explicit GGR topology disables FastEGR L-shape automatically.
    ({"place_io_engine": "ecc", "l_shape_routability_flag": 1, "l_shape_use_ggr_topology": 1,
      "l_direction_use_gpugr": 1},
     dict(fast_egr_l_shape_flag=0)),
])
def test_fast_egr_defaults_and_opt_out_matrix(cfg, expected):
    loaded = _load_params_json(None)
    loaded.fromJson(cfg)
    for key, val in expected.items():
        actual = getattr(loaded, key)
        assert actual == (pytest.approx(val) if isinstance(val, float) else val), key
    adapter.validate_fast_egr_params(loaded)


def test_direct_fromjson_and_explicit_flag_preservation():
    # Direct Params().fromJson without params.json also defaults to FastEGR on ECC placement.
    p = Params()
    p.fromJson({
        "place_io_engine": "ecc", "routability_opt_flag": 1, "l_shape_routability_flag": 1,
        "adjust_gpugr_area_flag": 1, "l_direction_use_gpugr": 1, "legalize_flag": 1,
    })
    assert p.fast_egr_l_shape_flag == p.fast_egr_area_adjust_flag == 1
    assert p.l_shape_update_interval == 15 and p.fast_egr_congestion_net_weight_flag == 1
    assert RoutabilityController.resolve_route_map_source(p) == "fast_egr"

    seq = Params()
    seq.fromJson({"global_place_flag": 1})
    assert seq.fast_egr_l_shape_flag == 0
    seq.fromJson({"fast_egr_l_shape_flag": 1})
    assert seq.fast_egr_congestion_net_weight_flag == 1

    # Explicit _{key}_explicit flags prevent normalization from overriding FastEGR flags.
    explicit = _load_params_json(None)
    explicit.fast_egr_l_shape_flag = 0
    explicit._fast_egr_l_shape_flag_explicit = True
    explicit.fromJson({"place_io_engine": "ecc", "l_shape_routability_flag": 1})
    assert explicit.fast_egr_l_shape_flag == 0


def test_flow_isolation_and_cli_overrides():
    from dreamplace.flows.config.resolver import apply_flow_defaults, resolve_flow_config
    from dreamplace.ops.steiner_topo.ggr_l_shape_topology import (
        use_ggr_l_shape_topology,
        validate_ggr_l_shape_topology_params,
    )

    # FlowKind.JOINT keeps FastEGR and 3-tier cell padding disabled.
    joint = _load_params_json(None)
    joint.fromJson({"place_io_engine": "ecc", "flow_kind": "joint", "routability_opt_flag": 1})
    apply_flow_defaults(joint)
    assert joint.fast_egr_l_shape_flag == joint.fast_egr_area_adjust_flag == 0
    assert joint.fast_egr_congestion_net_weight_flag == 0
    assert joint.cell_padding_max_utilization == pytest.approx(0.0)
    assert joint.cell_padding_single_side_max_utilization == pytest.approx(0.0)

    # Default ECC timing+routability (S5B1) enables full FastEGR GP + 3-tier cell padding.
    default_s5b1 = _load_params_json(None)
    default_s5b1.fromJson({"place_io_engine": "ecc", "timing_opt_enabled": 1})
    apply_flow_defaults(default_s5b1)
    assert default_s5b1.fast_egr_l_shape_flag == 1
    assert default_s5b1.fast_egr_area_adjust_flag == 1
    assert default_s5b1.fast_egr_congestion_net_weight_flag == 1
    assert default_s5b1.cell_padding_max_utilization == pytest.approx(0.88)
    assert default_s5b1.cell_padding_single_side_max_utilization == pytest.approx(0.90)

    # Legalize-only with timing_opt_enabled=1 keeps FastEGR and 3-tier caps off (including CLI "0").
    s5b1_lg_only = _load_params_json(None)
    s5b1_lg_only.fromJson({"place_io_engine": "ecc", "timing_opt_enabled": 1, "global_place_flag": "0", "legalize_flag": 1})
    apply_flow_defaults(s5b1_lg_only)
    assert s5b1_lg_only.fast_egr_l_shape_flag == 0
    assert s5b1_lg_only.fast_egr_area_adjust_flag == 0
    assert s5b1_lg_only.fast_egr_congestion_net_weight_flag == 0
    assert s5b1_lg_only.cell_padding_max_utilization == pytest.approx(0.0)
    assert s5b1_lg_only.cell_padding_single_side_max_utilization == pytest.approx(0.0)

    # Explicit opt-out survives timing_opt_enabled=1 on ECC; resolve_flow_config keeps OpenROAD off.
    opt_out_ecc = _load_params_json(None)
    opt_out_ecc.fromJson({
        "place_io_engine": "ecc", "timing_opt_enabled": 1,
        "fast_egr_l_shape_flag": 0, "fast_egr_area_adjust_flag": 0,
    })
    apply_flow_defaults(opt_out_ecc)
    assert opt_out_ecc.fast_egr_l_shape_flag == opt_out_ecc.fast_egr_area_adjust_flag == 0

    or_resolved = resolve_flow_config({"place_io_engine": "openroad", "timing_opt_enabled": 1})
    assert or_resolved["fast_egr_l_shape_flag"] == 0
    assert or_resolved["fast_egr_area_adjust_flag"] == 0
    assert or_resolved.get("cell_padding_max_utilization", 0.0) == pytest.approx(0.0)
    assert or_resolved.get("cell_padding_single_side_max_utilization", 0.0) == pytest.approx(0.0)

    or_params = _load_params_json(None)
    or_params.fromJson({"place_io_engine": "openroad", "timing_opt_enabled": 1})
    apply_flow_defaults(or_params)
    assert or_params.cell_padding_max_utilization == pytest.approx(0.0)
    assert or_params.cell_padding_single_side_max_utilization == pytest.approx(0.0)

    # Pin-only ECC inflation disables FastEGR area adjust.
    pin_only = _load_params_json(None)
    pin_only.fromJson({
        "place_io_engine": "ecc", "routability_opt_flag": 1,
        "adjust_rudy_area_flag": 0, "adjust_nctugr_area_flag": 0,
        "adjust_gpugr_area_flag": 0, "adjust_pin_area_flag": 1,
    })
    assert pin_only.fast_egr_area_adjust_flag == 0

    # String CLI "--l_shape_use_ggr_topology=0" agrees across FastEGR and GGR validators.
    cli_ggr = _load_params_json(None)
    cli_ggr.fromJson({"place_io_engine": "ecc", "l_shape_routability_flag": 1})
    cli_ggr.fromCmdLine(["--l_shape_use_ggr_topology=0"])
    assert cli_ggr.fast_egr_l_shape_flag == 1 and not use_ggr_l_shape_topology(cli_ggr)
    validate_ggr_l_shape_topology_params(cli_ggr)


def test_committed_topology_refresh_preserves_gp_padding_tier(tmp_path, monkeypatch):
    import dreamplace.flows.s5b1.committed_topology as ct_mod
    from dreamplace.macroPlaceDB import MacroPlaceDB

    # GP started with 2-side padding (0.86 <= 0.88), then buffer commit pushed padded util
    # to 0.885 (> 0.88). Terminal refresh must keep GP's 2-side tier so EXACT area matches.
    params = NS(
        result_dir=str(tmp_path),
        design_name=lambda: "s5b1_pad_lock",
        enable_fillers=1,
        scale_factor=1.0,
        cell_padding_sites=1,
        cell_padding_x=1.0,
        single_side_cell_padding_flag=0,
        cell_padding_max_utilization=0.88,
        cell_padding_single_side_max_utilization=0.90,
        repair_buffering_midplace_enable=False,
    )
    placedb = NS(
        site_width=1.0,
        num_movable_nodes=10,
        node_size_x=np.full(10, 6.85, dtype=np.float64),
        node_size_y=np.full(10, 1.0, dtype=np.float64),
        node_x=np.arange(10, dtype=np.float64) * 10.0,
        pin2node_map=np.arange(10, dtype=np.int32),
        pin_offset_x=np.full(10, 3.0, dtype=np.float64),
        total_space_area=100.0,
        total_movable_node_area=88.5,
        backend_caps={},
        crop_to_site=lambda val, axis, mode="down": float(int(np.floor(val))),
        _topology_refresh_param_baseline={
            "cell_padding_x": 0.0,
            "cell_padding_sites": 1,
            "single_side_cell_padding_flag": 0,
        },
    )

    def fake_refresh(**_kwargs):
        # Mirror rebuild_from_pydb restoring baseline then running _apply_cell_padding.
        base = placedb._topology_refresh_param_baseline
        params.cell_padding_x = base["cell_padding_x"]
        params.cell_padding_sites = base["cell_padding_sites"]
        params.single_side_cell_padding_flag = base["single_side_cell_padding_flag"]
        placedb.node_size_x = np.full(10, 6.85, dtype=np.float64)
        MacroPlaceDB._apply_cell_padding(placedb, params)
        placedb.total_movable_node_area = float(np.sum(placedb.node_size_x * placedb.node_size_y))
        return {"status": "ok"}

    backend = NS(
        commit_buffers=lambda req, output_dir=None: {"status": "accepted", "accepted_action_count": 0},
        refresh=fake_refresh,
    )

    class _FakeTerminalPlacer:
        def __init__(self, t_params, _db, _timer):
            self.t_params = t_params
            self.pos = [torch.zeros(20)]
            self.op_collections = NS(legality_check_op=lambda _p: True)
            self.last_placement_debug_summary = {}

        def __call__(self, _p, _db):
            return 1.0, 2.0, {}

        def run_sta_only(self, _p, _db):
            return 1.0, 2.0, {"timing_stage_summary": {"sta": {"wns": 0.0, "tns": 0.0}}}

    monkeypatch.setattr(ct_mod.NonLinearPlace, "NonLinearPlace", _FakeTerminalPlacer)
    monkeypatch.setattr("dreamplace.ops.placeio_common.physical_mutation.write_native_def", lambda *_a, **_k: None)
    monkeypatch.setattr("dreamplace.ops.routability.gpugr_context.write_back_movable_lpos", lambda *_a, **_k: None)

    owner = NS(
        terminal_request=NS(actions=[], to_summary=lambda: {}),
        terminal_commit_started=False,
        terminal_summary={"gp_area": {"movable": 88.5, "capacity": 100.0}},
        committed_buffer_count=0,
        committed_buffer_records=(),
        sync_native_sizing=lambda: {"status": "ok"},
        ops=NS(steiner_topo_op=NS(frozen_nets=None)),
        data=NS(),
        lane=NS(),
    )
    engine = NS(
        params=params,
        placedb=placedb,
        placer=NS(pos=[torch.zeros(20)], inflation_s5b1=owner),
        _physical_mutation_backend=lambda: backend,
        write_verilog=lambda *_a, **_k: None,
        _write_json_artifact=lambda *_a, **_k: None,
    )

    out = ct_mod.finalize_inflation_s5b1(engine)
    assert out["status"] == "ok"
    assert params.single_side_cell_padding_flag == 0
    assert params.cell_padding_sites == 1
    assert params.cell_padding_max_utilization == pytest.approx(0.88)
    assert params.cell_padding_single_side_max_utilization == pytest.approx(0.90)
