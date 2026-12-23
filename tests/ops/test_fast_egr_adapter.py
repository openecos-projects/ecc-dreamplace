# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from dreamplace.flows.config.resolver import apply_flow_defaults, resolve_flow_config
from dreamplace.macroPlaceDB import MacroPlaceDB
from dreamplace.ops.routability import fast_egr_adapter as adapter
from dreamplace.ops.routability.gpugr_context import invalidate_route_state
from dreamplace.ops.routability.l_shape_electric_potential import (
    compute_track_rho_components,
)
from dreamplace.ops.routability.routability_controller import RoutabilityController
from dreamplace.ops.routability.route_map_utils import (
    prepare_modularity_maps_from_fast_egr,
    project_xy_map,
)
from dreamplace.placer_cli import _load_params_json


@pytest.mark.parametrize("engine", ["ecc", "eccdb"])
def test_gp_defaults_and_opt_out(tmp_path, engine):
    config = dict(
        place_io_engine=engine,
        flow_kind="placement",
        timing_opt_enabled=1,
        global_place_flag=1,
        routability_opt_flag=1,
        l_shape_routability_flag=1,
        adjust_gpugr_area_flag=1,
    )
    path = tmp_path / "placement.json"
    path.write_text(json.dumps(config))
    cli = _load_params_json(path)
    apply_flow_defaults(cli)
    for p in (cli, SimpleNamespace(**resolve_flow_config(config))):
        assert p.fast_egr_l_shape_flag == p.fast_egr_area_adjust_flag == 1
        assert RoutabilityController.resolve_route_map_source(p) == "fast_egr"
        assert (
            p.cell_padding_max_utilization,
            p.cell_padding_single_side_max_utilization,
        ) == (0.88, 0.90)
    cli.fromCmdLine(
        [
            "--fast_egr_l_shape_flag=0",
            "--fast_egr_area_adjust_flag=false",
            "--cell_padding_max_utilization=0",
            "--cell_padding_single_side_max_utilization=0",
        ]
    )
    apply_flow_defaults(cli)
    assert not cli.fast_egr_l_shape_flag
    assert RoutabilityController.resolve_route_map_source(cli) == "gpugr"
    assert (
        cli.cell_padding_max_utilization,
        cli.cell_padding_single_side_max_utilization,
    ) == (0, 0)


@pytest.mark.parametrize(
    "override",
    [
        {"global_place_flag": 0},
        {"flow_kind": "sta"},
        {"place_io_engine": "mock"},
    ],
)
def test_other_modes_do_not_inherit_fast_egr(override):
    p = resolve_flow_config(
        {"place_io_engine": "ecc", "routability_opt_flag": 1, **override}
    )
    assert p["fast_egr_l_shape_flag"] == p["fast_egr_area_adjust_flag"] == 0
    assert (
        p["cell_padding_max_utilization"]
        == p["cell_padding_single_side_max_utilization"]
        == 0
    )


@pytest.mark.parametrize("area,sides", [(120, 2), (105, 1), (101, 0)])
def test_padding_steps_down_as_capacity_tightens(area, sides):
    db = SimpleNamespace(
        site_width=1,
        total_space_area=area,
        num_movable_nodes=1,
        node_size_x=np.array([8.0]),
        node_size_y=np.array([10.0]),
        node_x=np.array([0.0]),
        pin2node_map=np.array([0]),
        pin_offset_x=np.array([4.0]),
        crop_to_site=lambda val, axis, mode: np.floor(val),
    )
    params = SimpleNamespace(
        cell_padding_sites=1,
        single_side_cell_padding_flag=0,
        cell_padding_max_utilization=0.88,
        cell_padding_single_side_max_utilization=0.90,
    )
    MacroPlaceDB._apply_cell_padding(db, params)
    assert params.cell_padding_sites == int(sides > 0)
    assert params.single_side_cell_padding_flag == int(sides == 1)
    assert db.node_size_x[0] == 8 + sides
    assert db.node_x[0] + db.pin_offset_x[0] == 4


def test_terminal_refresh_preserves_gp_padding():
    from dreamplace.flows.s5b1.committed_topology import _keep_gp_padding

    original = dict(cell_padding_sites=1, single_side_cell_padding_flag=0)
    db = SimpleNamespace(_topology_refresh_param_baseline=original)
    p = SimpleNamespace(
        cell_padding_max_utilization=0.88,
        cell_padding_single_side_max_utilization=0.90,
        cell_padding_sites=1,
        single_side_cell_padding_flag=1,
    )
    with pytest.raises(RuntimeError, match="refresh failed"), _keep_gp_padding(p, db):
        assert db._topology_refresh_param_baseline["single_side_cell_padding_flag"] == 1
        assert (
            p.cell_padding_max_utilization,
            p.cell_padding_single_side_max_utilization,
        ) == (0, 0)
        raise RuntimeError("refresh failed")
    assert db._topology_refresh_param_baseline is original
    assert (
        p.cell_padding_max_utilization,
        p.cell_padding_single_side_max_utilization,
    ) == (0.88, 0.90)


def test_project_xy_map_keeps_small_margins_on_large_die():
    width, bins = 10_000_000, 512
    die_map = torch.zeros((bins, 1), dtype=torch.float64)
    die_map[0, 0] = 1.0
    margin = 10_000
    core_map = project_xy_map(
        die_map, (0, 0, width, width), (margin, 0, width - margin, width), bins, 1
    )
    overlap = width / bins - margin
    core_bin_width = (width - 2 * margin) / bins
    assert core_map[0, 0].item() == pytest.approx(overlap / core_bin_width)


@pytest.fixture
def placement():
    params = SimpleNamespace(
        scale_factor=0.5,
        shift_factor=[100.0, 200.0],
        cell_padding_x=2.0,
        num_bins_x=2,
        num_bins_y=3,
        num_threads=1,
    )
    db = SimpleNamespace(
        xl=0.0,
        yl=0.0,
        xh=100.0,
        yh=200.0,
        num_bins_x=8,
        num_bins_y=8,
        num_movable_nodes=2,
        num_nodes=3,
        pin2net_map=np.array([0, 0, 1]),
        node_size_x=np.ones(3),
        node_size_y=np.ones(3),
        min_wire_widths=[1.0],
        net_names=[b"data", b"clock"],
        clock_net_names=["clock", "alias"],
        net_name2id_map={b"alias": 2},
    )
    topo = SimpleNamespace(
        newx=torch.tensor([2.0, 5.0, 7.0, 4.0]),
        newy=torch.tensor([1.0, 3.0, 5.0, 2.0]),
        net_steiner_start=torch.tensor([3, 4, 4]),
        flat_pin_from=torch.tensor([0, -1, 3]),
        flat_pin_to=torch.tensor([3, -1, 1]),
    )
    pos = torch.tensor([0.0, 3.0, 9.0, 4.0, 5.0, 9.0], dtype=torch.float64)
    return params, db, pos, topo


def test_flute_coordinates_and_history(placement, monkeypatch):
    params, db, _, _ = placement
    refresh = Mock(
        return_value={
            "metrics": {},
            "hard_l_dir": [0, -1, 1],
            **{
                f"{name}_{axis}": np.full((2, 3), value, np.float32)
                for name, value in (
                    ("raw_capacity", 1),
                    ("fix_usage", 2),
                    ("mov_usage", 3),
                    ("wire_demand", 4),
                    ("via_demand", 5),
                )
                for axis in ("h", "v")
            },
        }
    )
    session = SimpleNamespace(refresh=refresh)
    created_configs = []
    monkeypatch.setattr(
        adapter,
        "_load_ecc_py",
        lambda: SimpleNamespace(
            FastEgrSession=lambda **kw: (created_configs.append(kw["config_dict"]), session)[1]
        ),
    )
    result = adapter.prepare_l_shape_inputs_from_fast_egr(*placement)
    args = refresh.call_args.kwargs
    assert "exact_track_clearance" not in created_configs[-1]
    assert "node_x" not in args and "node_y" not in args
    np.testing.assert_array_equal(args["steiner_y"], [202, 206, 210, 204])
    np.testing.assert_array_equal(args["edge_net_id"], [0, -1, 0])
    np.testing.assert_array_equal(args["ignored_net_ids"], [1, 2])
    assert torch.all(result["fix_usage_map_h"] == 2 + 3 + 5)
    assert torch.all(result["demand_map"] == 2 * (4 + 5))
    assert not args["config_dict"]["reset_history"]
    db.node_size_y[:2] += [0.5, -0.5]
    adapter.prepare_l_shape_inputs_from_fast_egr(*placement)
    assert refresh.call_args.kwargs["config_dict"]["reset_history"]
    invalidate_route_state(db)
    assert not hasattr(db, "_fast_egr_session")


def test_occupancy_clamps_fixed_usage_only():
    capacity = torch.ones(2, 2)
    rho = compute_track_rho_components(
        capacity * 0.25,
        capacity,
        capacity * 1.5,
        1,
        clamp_initial_density_to_capacity=True,
    )
    assert torch.all(rho["initial_density_tracks"] == capacity)
    assert torch.all(rho["occupancy_tracks"] == 1.25)


def test_missing_session_never_reimports_the_extension(monkeypatch):
    monkeypatch.setitem(adapter.sys.modules, "ecc_tools_bin.ecc_py", SimpleNamespace())
    monkeypatch.delitem(adapter.sys.modules, "ecc_py", raising=False)
    with pytest.raises(ImportError, match="FastEgrSession"):
        adapter._load_ecc_py()
    assert "ecc_py" not in adapter.sys.modules


def _load_legacy_design():
    try:
        ecc_py = adapter._load_ecc_py()
    except ImportError:
        pytest.skip("Requires the ECC native module")
    data = (
        Path(__file__).resolve().parents[3]
        / "ecc-tools/src/operation/iMJ/test/test_antenna_checker/data"
    )
    if not data.is_dir():
        pytest.skip("Requires the ecc-tools antenna test fixture")
    assert ecc_py.tech_lef_init(data / "tech.lef")
    assert ecc_py.lef_init([data / "cell.lef"])
    assert ecc_py.def_init(data / "design.def.in")


def _load_eccdb_design(tmp_path, params):
    from dreamplace.ops.placeio_eccdb.place_io import PlaceIOFunction

    native = getattr(pytest.importorskip("ecc_tools_bin.ecc_py"), "eccdb", None)
    if native is None:
        pytest.skip("Installed ECC native module has no eccdb bindings")
    tech = tmp_path / "routing.lef"
    tech.write_text(
        """VERSION 5.8 ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.2 ;
  WIDTH 0.1 ;
  SPACING 0.1 ;
END M1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.2 ;
  WIDTH 0.1 ;
  SPACING 0.1 ;
END M2
END LIBRARY
""", encoding="utf-8")
    design = tmp_path / "supply.def"
    design.write_text(
        """VERSION 5.8 ;
DESIGN supply ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 30000 30000 ) ;
END DESIGN
""", encoding="utf-8")
    return PlaceIOFunction.read(params, native.Database.open_lef_def([str(tech)], str(design)))


@pytest.mark.parametrize("engine", ["ecc", "eccdb"])
def test_live_fast_egr(placement, tmp_path, engine):
    params, db, pos, topo = placement
    params.place_io_engine = engine
    if engine == "eccdb":
        db.rawdb = _load_eccdb_design(tmp_path, params)
    else:
        _load_legacy_design()
    params.soft_l_assignment = 1
    db.xh = db.yh = 15000
    topo.newx = torch.tensor([1000.0, 2000.0, 5000.0, 12000.0])
    topo.newy = torch.tensor([1000.0, 3000.0, 6000.0, 14000.0])
    result = adapter.prepare_l_shape_inputs_from_fast_egr(*placement)
    assert result["hard_l_dir"].shape == result["soft_l_prob"].shape == (3,)
    assert result["metrics"]["total_diagonal_edges"] == 2
    db.flat_net2pin_map, db.flat_net2pin_start_map = [0, 1, 2], [0, 2, 3]
    db.pin2node_map = [0, 1, 2]
    db.num_routing_grids_x, db.num_routing_grids_y = 4, 5
    pins = torch.cat((topo.newx[:3], topo.newy[:3]))
    op = adapter.FastEGRAreaAdjust(params, db, lambda _: pins)
    utilization = op(pos)
    assert utilization.shape == (4, 5) and torch.isfinite(utilization).all()
    assert (utilization >= 1).all() and op.last_metrics["gr_wirelength"] > 0
    maps = prepare_modularity_maps_from_fast_egr(db, op, pos)
    assert maps["solver_demand_map"].shape == utilization.shape
    assert torch.isfinite(maps["solver_demand_map"]).all()


@pytest.mark.parametrize("engine", ["ecc", "eccdb"])
def test_eccdb_session_uses_owner_and_invalidates_on_topology_change(placement, monkeypatch, engine):
    params, db, _, _ = placement
    params.place_io_engine = engine
    factory = Mock(side_effect=[object(), object(), object()])
    db.rawdb = SimpleNamespace(create_fast_egr_session=factory)
    monkeypatch.setattr(adapter, "_load_ecc_py", lambda: pytest.fail("unexpected legacy binding"))
    session = adapter.get_or_create_fast_egr_session(params, db, 4, 5)
    assert adapter.get_or_create_fast_egr_session(params, db, 4, 5) is session
    options, = factory.call_args.args
    assert (options["nx"], options["ny"]) == (4, 5)
    assert "build_netlist_from_idb" not in options
    db.topology_generation = 1
    refreshed = adapter.get_or_create_fast_egr_session(params, db, 4, 5)
    assert refreshed is not session
    db.rawdb = SimpleNamespace(create_fast_egr_session=factory)
    assert adapter.get_or_create_fast_egr_session(params, db, 4, 5) is not refreshed
    assert factory.call_count == 3
