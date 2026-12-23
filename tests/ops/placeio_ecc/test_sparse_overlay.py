"""Sparse timing uses the remapped state graph for every candidate."""

from types import SimpleNamespace

import pytest

from dreamplace.flows.baselines.repair_buffering import resolve_repair_timing_config
from dreamplace.ops.placeio_ecc.buffer_session import PlaceIOBufferSession
from dreamplace.ops.placeio_ecc.repair_timing import plan_timing_repair
from dreamplace.ops.placeio_ecc.timing_schema import validate_timing_schema
from dreamplace.ops.rebuffer.timing_model import RebufferTimingModel
from tests.ops.placeio_ecc.test_native_timing_campaign import _action
from tests.ops.placeio_ecc.test_timing_carrier import _schema3_base, _sign_sparse_dict


@pytest.fixture
def sparse_session(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("schema-3 overlay entered schema-2 incremental timing")

    monkeypatch.setattr(
        "dreamplace.ops.placeio_ecc.current_timing.IncrementalTimingState", forbidden
    )
    monkeypatch.setattr(
        "dreamplace.ops.placeio_ecc.persistent_timing.PersistentTimingRuntime",
        forbidden,
    )
    base = _schema3_base()
    # Tighten the sys check and drive a long wire with a weak BUF1.
    base.timing_sparse["arrays"]["check_values"][:2] = 0
    _sign_sparse_dict(base.timing_sparse)
    base.node_x[2] = 800000.0
    for prefix in ("r", "f"):
        getattr(base, f"{prefix}_delay_flat_luts_values")[0] = [10, 10110, 20, 10120]
    model = RebufferTimingModel(base, use_pin_offset=False)
    session = PlaceIOBufferSession(SimpleNamespace(pydb=base), timing_model=model)
    session.begin()
    return session


def _resize():
    return dict(
        action_kind="resize_cell",
        instance_name="u",
        node_id=0,
        net_name="n1",
        target_cell_index=1,
        target_master_name="BUF2",
    )


def test_sparse_insert_resize_and_restore(sparse_session):
    session = sparse_session
    model = session.timing_model
    root = session.checkpoint()["checkpoint_id"]
    initial = session.evaluate()
    session.apply([_action(session.overlay)])
    inserted = session.evaluate()
    assert inserted["wns_ps"] > initial["wns_ps"]
    assert validate_timing_schema(model.active_pydb).statistics()["num_states"] == 12
    checkpoint = session.checkpoint()["checkpoint_id"]

    session.apply([_resize()])
    mixed = session.evaluate()
    assert mixed["wns_ps"] > inserted["wns_ps"]
    assert model.active_pydb.node_master_names[0] == "BUF2"
    assert model.pydb.node_master_names[0] == "BUF1"
    assert validate_timing_schema(model.active_pydb).statistics()["num_states"] == 12
    session.strip_net("n1")
    resized = session.evaluate()
    assert resized["wns_ps"] > initial["wns_ps"]
    assert validate_timing_schema(model.active_pydb).statistics()["num_states"] == 8
    assert session.export_actions()[0]["action_kind"] == "resize_cell"
    session.restore(checkpoint)
    assert session.evaluate()["wns_ps"] == inserted["wns_ps"]
    session.restore(root)
    assert session.evaluate()["wns_ps"] == initial["wns_ps"]
    assert getattr(model, "_persistent_timing_runtime", None) is None


@pytest.mark.parametrize("resize_first", [False, True])
def test_sparse_repair_accepts_improving_candidates(sparse_session, resize_first):
    if resize_first:
        sparse_session.apply([_resize()])
        sparse_session.evaluate()
    config = resolve_repair_timing_config(
        {
            f"use_native_timing_{key}": False
            for key in ("graph", "queue", "evaluation", "planning")
        }
    )
    result = plan_timing_repair(
        sparse_session, sparse_session.timing_model, max_passes=2, config=config
    )
    assert result["status"] == "ok" and result["accepted_actions"]
    kinds = {action["action_kind"] for action in result["accepted_actions"]}
    assert "buffer_insert" in kinds
    assert ("resize_cell" in kinds) == resize_first
    assert all(step["status"] != "evaluate_failed" for step in result["passes"])
    for metric in ("wns_ps", "tns_ps"):
        assert result["final"][metric] > result["baseline"][metric]
