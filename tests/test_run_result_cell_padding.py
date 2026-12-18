"""The result of a run says which cell padding the run kept."""

from types import SimpleNamespace

import torch
from dreamplace.cell_padding import cell_padding_report, record_requested_cell_padding
from dreamplace.NonLinearPlace import NonLinearPlace
from dreamplace.Placer import PlacementEngine


def _sizing_engine(params_extra=None):
    engine = object.__new__(PlacementEngine)
    engine.params = SimpleNamespace(
        diff_opt_enabled=0,
        flow_kind="sizing",
        timing_action_gradient_mode="lut_action",
        **(params_extra or {}),
    )
    return engine


def test_the_result_carries_the_padding_whichever_flow_produced_it():
    engine = _sizing_engine()
    record_requested_cell_padding(engine.params, 2.0, 2.0)
    engine.run_diff_sizing = lambda: {"status": "ok", "flow_kind": "sizing"}

    assert engine.run() == {
        "status": "ok",
        "flow_kind": "sizing",
        "cell_padding": {"requested_sites": 1, "effective_sites": 1, "reduced_by": []},
    }


def test_a_run_without_padding_returns_its_result_unchanged():
    engine = _sizing_engine()
    sentinel = {"status": "ok", "flow_kind": "sizing"}
    engine.run_diff_sizing = lambda: sentinel

    assert engine.run() is sentinel
    assert "cell_padding" not in sentinel


def test_a_failed_padded_legalization_is_retried_and_recorded(monkeypatch):
    params = SimpleNamespace(cell_padding_x=1.0)
    record_requested_cell_padding(params, 1.0, 1.0)
    placedb = SimpleNamespace(site_width=1.0, regions=[])
    attempts = []

    def legalize(pos):
        attempts.append(float(params.cell_padding_x))
        return pos

    placer = SimpleNamespace(
        op_collections=SimpleNamespace(
            legalize_op=legalize,
            # Legal only once the padding is gone.
            legality_check_op=lambda pos: float(params.cell_padding_x) == 0.0,
        ),
        data_collections=SimpleNamespace(),
        pos=[torch.zeros(2)],
        _egr_padding_state=None,
    )
    monkeypatch.setattr(
        "dreamplace.cell_padding.set_active_cell_padding",
        lambda params, placedb, data, pos, target: setattr(
            params, "cell_padding_x", target
        ),
    )

    NonLinearPlace._legalize_with_padding_fallback(placer, params, placedb)

    assert attempts == [1.0, 0.0]
    assert cell_padding_report(params) == {
        "requested_sites": 1,
        "effective_sites": 0,
        "reduced_by": ["legalization"],
    }
