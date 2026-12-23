"""Check wire RC consistency and port eligibility at the native planner boundary."""

from types import SimpleNamespace

import numpy as np
import pytest
from dreamplace.ops.rebuffer import repair_design
from test_repair_design import _characterization, _design, _liberty, _steiner, _timing


@pytest.fixture
def planner_inputs(monkeypatch):
    pydb = SimpleNamespace(
        net_names=["n"],
        pin_names=["driver:Y", "load:A"],
        node_names=["driver", "load"],
        flat_libcell_names=["DRV", "BUF", "SINK"],
    )
    captured = []

    def model_factory(current_pydb, **kwargs):
        captured.append((current_pydb, kwargs))
        return SimpleNamespace(baseline=SimpleNamespace(as_dict=lambda: {}))

    monkeypatch.setattr(repair_design, "RebufferTimingModel", model_factory)
    monkeypatch.setattr(
        repair_design, "build_liberty_view_from_pydb", lambda _: {"status": "ok", **_liberty()}
    )
    monkeypatch.setattr(
        repair_design,
        "characterize_buffers_from_pydb",
        lambda _: {"status": "ok", **_characterization()},
    )
    monkeypatch.setattr(
        repair_design,
        "steiner_payload",
        lambda *args, **kwargs: {"status": "ok", **_steiner()},
    )
    monkeypatch.setattr(repair_design, "timing_payload", lambda *args, **kwargs: _timing())
    design = _design()
    design["status"] = "ok"
    monkeypatch.setattr(repair_design, "build_rebuffer_design_from_pydb", lambda _: design)
    # OpenROAD ordering needs pin-cap metadata absent from this minimal design.
    legacy_order = {
        "repair_design_reverse_topological": False,
        "repair_design_local_update": False,
        "repair_design_load_slew_annotation": False,
    }
    return pydb, design, captured, legacy_order


@pytest.mark.parametrize("supplied_model", [False, True])
def test_direct_planner_and_timing_model_share_wire_rc(planner_inputs, supplied_model):
    pydb, _, captured, legacy_order = planner_inputs
    wire_rc = {"r_unit": 0.653, "c_unit": 1.8889e-4}
    model = (
        SimpleNamespace(**wire_rc, baseline=SimpleNamespace(as_dict=lambda: {}))
        if supplied_model
        else None
    )
    result = repair_design.plan_repair_design_from_pydb(
        pydb,
        model,
        config=legacy_order if supplied_model else {**wire_rc, **legacy_order},
    )

    assert result["status"] == "ok", result
    assert captured == ([] if supplied_model else [(pydb, wire_rc)])
    assert {key: result["config"][key] for key in wire_rc} == wire_rc
    if supplied_model:
        with pytest.raises(ValueError, match="r_unit does not match its timing model"):
            repair_design.plan_repair_design_from_pydb(pydb, model, config={"r_unit": 0.914})


@pytest.mark.parametrize("bidirectional", [False, True])
def test_repair_preserves_bidirectional_port_drive(planner_inputs, bidirectional):
    pydb, design, _, config = planner_inputs
    pydb.num_terminal_NIs = 1
    pydb.pin2node_map = design["pin2node_map"]
    pydb.pin2net_map = design["pin2net_map"]
    pydb.start_points = [1] if bidirectional else []
    pydb.end_points = [1]
    pydb.net2driver_pin_map = design["net2driver_pin_map"] = np.array([0], dtype=np.int32)
    result = repair_design.plan_repair_design_from_pydb(
        pydb,
        config={
            **config,
            "resize_drivers": False,
            "repair_net_tree": False,
            "repair_design_openroad_repeater_resize": False,
        },
    )
    assert result["status"] == "ok", result
    assert [action["net_name"] for action in result["actions"]] == ([] if bidirectional else ["n"])
    assert pydb.net2driver_pin_map.tolist() == [0]
