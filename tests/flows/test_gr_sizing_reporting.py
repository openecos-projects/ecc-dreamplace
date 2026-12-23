"""GR coverage reports use the prepared snapshot after native exclusions."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from dreamplace.flows.post_gp import rc_sizing as gr_sizing


@pytest.mark.parametrize(
    "bidirectional, net_ids, filtered", [(False, [0], 0), (False, [], 1), (True, [], 1)]
)
@pytest.mark.parametrize("auto_adjust, expected_grid", [(0, (8, 8)), (1, (32, 16))])
@pytest.mark.parametrize("backend, rrr_iters", [("cpu_pr_mt", 0), ("cpu_pr_maze", 3)])
def test_prepare_reports_snapshot_eligibility(
    tmp_path,
    monkeypatch,
    bidirectional,
    net_ids,
    filtered,
    auto_adjust,
    expected_grid,
    backend,
    rrr_iters,
):
    monkeypatch.delenv("ECC_DREAMPLACE_KEEP_TEMP_DEF", raising=False)
    definition = tmp_path / "input.def"
    definition.write_text("fixture")
    params = SimpleNamespace(
        lef_input=["fixture.lef"],
        result_dir=str(tmp_path),
        def_input=str(definition),
        design_name=lambda: "fixture",
        num_threads=1,
        route_num_bins_x=8,
        route_num_bins_y=8,
        auto_adjust_bins=auto_adjust,
        gpugr_backend=backend,
        gr_sizing_rrr_iters=rrr_iters,
        dtype="float32",
    )
    placedb = SimpleNamespace(
        pin_names=["U:Y", "PORT"],
        net_names=["N"],
        node_names=["U", "PORT"],
        num_terminal_NIs=1,
        pin2node_map=np.array([0, 1]),
        start_points=np.array([0, 1] if bidirectional else [0]),
        end_points=np.array([0, 1]),
        pin2net_map=np.array([0, 0]),
        net2driver_pin_map=np.array([0]),
        num_bins_y=16,
        xl=0.0,
        yl=0.0,
        xh=200.0,
        yh=100.0,
    )
    for name in (
        "node_x",
        "node_y",
        "node_size_x",
        "node_size_y",
        "pin_offset_x",
        "pin_offset_y",
        "inst_libcell_offset",
    ):
        setattr(placedb, name, np.zeros(2))
    snapshot = SimpleNamespace(
        net_ids=torch.tensor(net_ids),
        filtered_net_count=filtered,
        model_report={},
        parent=torch.zeros(len(net_ids)),
        edge_parent=torch.empty(0),
        valid_pin_ids=torch.arange(2 if net_ids else 0),
        wire_cap=torch.zeros(len(net_ids)),
    )

    route_calls = []

    def route(**kwargs):
        route_calls.append(kwargs)
        (tmp_path / "gr_parasitics").mkdir()
        return {
            "timing_route_pack": {"pin_access_model": "fixture", "layer_names": ["M2"]},
            "metrics": {"parser_cache_hit": False, "gpugr_backend": backend},
        }

    monkeypatch.setattr(gr_sizing, "clock_net_ids", lambda db: set())
    monkeypatch.setattr(gr_sizing, "XplaceGPUGR", lambda *args: SimpleNamespace(run_gpugr=route))
    monkeypatch.setattr(
        gr_sizing.RCParameters,
        "from_lefs",
        lambda *args: SimpleNamespace(sources=[], via_cap_model="fixture"),
    )

    def prepare(pack, rc, mapping, identity, *, dtype):
        assert mapping.eligible_nets.tolist() == [not bidirectional]
        return SimpleNamespace(snapshot=snapshot)

    monkeypatch.setattr(gr_sizing.GRParasiticsOp, "prepare", prepare)
    gr_sizing.prepare_gr_sizing(params, placedb)
    assert route_calls == [
        {
            "input_def": str(definition),
            "out_dir": str(tmp_path / "gr_parasitics"),
            "design_name": "fixture",
            "threads": 1,
            "route_xsize": expected_grid[0],
            "route_ysize": expected_grid[1],
            "rrr_iters": rrr_iters,
            "backend": backend,
            "keep_temp_def": False,
            "include_timing_route_pack": True,
            "profile_enabled": True,
        }
    ]
    report = placedb.gr_sizing.report
    assert report["bidirectional_port_nets"] == (["N"] if bidirectional else [])
    assert json.loads((tmp_path / "gr_parasitics" / "snapshot.json").read_text()) == report
    assert {key: report[key] for key in ("eligible_nets", "filtered_nets", "covered_pins")} == {
        "eligible_nets": len(net_ids),
        "filtered_nets": filtered,
        "covered_pins": 2 if net_ids else 0,
    }


def test_sdc_clock_ports_include_generated_clock(tmp_path):
    sdc = tmp_path / "fixture.sdc"
    sdc.write_text(
        "set clk_name clk\n"
        "set clk_port_name {clk}\n"
        "set clk_period [expr 1000.0 / 1000]\n"
        "set clk_port [get_ports $clk_port_name]\n"
        "create_clock -name $clk_name -period $clk_period $clk_port\n"
        "create_generated_clock -name div -source [get_ports clk] "
        "[get_ports clk_div]\n"
        "create_clock -name __VIRTUAL_CLK__ -period 1.0\n"
    )
    params = SimpleNamespace(design_inputs={"sdc": str(sdc)})

    assert gr_sizing._sdc_clock_port_names(params) == {"clk", "clk_div"}
