import json
import runpy
from types import SimpleNamespace

import pytest
import torch

import dreamplace.NonLinearPlace as nonlinear
import dreamplace.Placer as placer_module
from dreamplace.eval_telemetry import DiffTelemetry
from dreamplace.flows.baselines import repair_buffering
from dreamplace.flows.discrete.buffer_commit import DirectBufferCommitSession
from dreamplace.flows.gp.continuation import MidplaceRestart
from dreamplace.flows.s5b1.committed_topology import (
    finalize_discrete_window,
    refresh_committed_topology,
)
from dreamplace.ops.openroad_handoff import PlacementHandoffSession
from dreamplace.Placer import PlacementEngine, _PlacementPruned


def _read_events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _request_prune(path, attempt_id):
    path.write_text(json.dumps({
        "schema_version": 1,
        "attempt_id": attempt_id,
        "action": "prune",
        "requested_by": "user",
        "requested_at_utc": "2026-01-01T00:00:00Z",
        "reason_code": "test",
        "summary": "Stop placement",
    }))


@pytest.mark.parametrize(
    ("slew", "cap", "expected_slew", "expected_cap"),
    [(0.25, 0.0125, 0.25, 12.5), (None, None, None, None)],
)
def test_f2_event_uses_ns_for_timing_and_ff_for_capacitance(
    tmp_path, slew, cap, expected_slew, expected_cap,
):
    path = tmp_path / "events.jsonl"
    writer = DiffTelemetry(
        SimpleNamespace(eval_telemetry_path=path, eval_attempt_id="a"), "diff_sizing"
    )
    model = SimpleNamespace(
        op_collections=SimpleNamespace(
            timing_propagation_op=SimpleNamespace(
                last_total_slew_violation=slew,
                last_total_cap_violation=cap,
            ),
            hpwl_op=lambda pos: 40.0,
        ),
        get_total_leakage=lambda: 2.0,
    )

    writer.emit(model, None, -250.0, -1750.0)

    event, = _read_events(path)
    assert event["fidelity"] == "F2"
    assert event["metrics"] == {
        "wns_ns": -0.25,
        "tns_ns": -1.75,
        "slew_ns": expected_slew,
        "cap_ff": expected_cap,
        "leakage": 2.0,
        "hpwl_dbu": 40.0,
    }


def _legalization_params(tmp_path):
    return SimpleNamespace(
        timing_opt_flag=0,
        global_place_flag=0,
        legalize_flag=1,
        macro_place_flag=0,
        plot_flag=0,
        stop_overflow=0.1,
        eval_attempt_id="a",
        eval_control_path=tmp_path / "control.json",
        result_dir=str(tmp_path),
        design_name=lambda: "test",
    )


def _legalization_placer(monkeypatch):
    placer = object.__new__(nonlinear.NonLinearPlace)
    placer.pos = [torch.tensor([1.0, 2.0])]
    placer.data_collections = SimpleNamespace(
        get_size_var=lambda: None,
        get_vt_var=lambda: None,
    )
    placer.op_collections = SimpleNamespace(
        hpwl_op=lambda pos: torch.tensor(3.0),
        legalize_op=lambda pos: pytest.fail("legalizer ran after pruning"),
    )
    for name in (
        "_validate_sizing_mode",
        "_write_backend_capability_artifact",
        "_validate_backend_capabilities",
        "_reset_size_debug_trace",
        "_reset_discrete_gradient_topk_trace",
        "_reset_full_step_profile",
        "_reset_timing_obj_profile",
        "_reset_diff_tdp_gate_summary",
        "_reset_legacy_net_weight_gate_summary",
    ):
        monkeypatch.setattr(placer, name, lambda *args: None)
    return placer


def test_standalone_legalization_honors_prune_before_mutation(tmp_path, monkeypatch):
    params = _legalization_params(tmp_path)
    _request_prune(params.eval_control_path, params.eval_attempt_id)
    placer = _legalization_placer(monkeypatch)
    engine = object.__new__(PlacementEngine)
    engine.params, engine.placedb, engine.placer = params, SimpleNamespace(), placer
    original_pos = placer.pos[0].clone()

    with pytest.raises(_PlacementPruned):
        engine.place(reuse_existing=True)

    assert torch.equal(placer.pos[0], original_pos)
    assert engine.rsmt == engine.hpwl == float("inf")
    summary = json.loads((tmp_path / "test_placement_debug_summary.json").read_text())
    assert summary["status"] == "pruned"
    assert summary["stop_reason"] == "evaluator_pruned"
    assert summary["optimizer_steps"] == 0
    assert summary["entered_legalization"] is False
    assert summary["skipped_legalization_reason"] == "evaluator_pruned"


def _pruned_terminal_placer(params, monkeypatch):
    _request_prune(params.eval_control_path, params.eval_attempt_id)
    terminal = _legalization_placer(monkeypatch)
    terminal.op_collections.legality_check_op = lambda pos: False
    terminal.run_sta_only = lambda *_: pytest.fail("STA ran after pruning")
    monkeypatch.setattr(nonlinear, "NonLinearPlace", lambda *_: terminal)
    monkeypatch.setattr(
        "dreamplace.ops.routability.gpugr_context.write_back_movable_lpos", lambda *_: None
    )
    return terminal


def _s5b1_terminal_case(tmp_path, monkeypatch, engine_cls=PlacementEngine):
    params = _legalization_params(tmp_path)
    params.enable_fillers = 1
    terminal = _pruned_terminal_placer(params, monkeypatch)
    engine = object.__new__(engine_cls)
    engine.params = params
    engine.placedb = SimpleNamespace(total_movable_node_area=1.0)
    engine.placer = SimpleNamespace(pos=terminal.pos)
    engine._eval_telemetry = nonlinear._EvalTelemetry(params)
    engine._physical_mutation_backend = lambda: SimpleNamespace(
        commit_buffers=lambda request, **kwargs: {"status": "skipped"},
        refresh=lambda **kwargs: {"status": "ok"},
    )
    owner = SimpleNamespace(
        terminal_request=SimpleNamespace(actions=[], to_summary=lambda: {}),
        terminal_commit_started=False,
        terminal_summary={"gp_area": {"movable": 1.0}},
        sync_native_sizing=lambda: {},
        ops=SimpleNamespace(steiner_topo_op=None),
        data=SimpleNamespace(),
        lane=SimpleNamespace(),
    )
    return engine, owner, terminal


def test_s5b1_terminal_prune_preserves_debug_summary(tmp_path, monkeypatch):
    engine, owner, terminal = _s5b1_terminal_case(tmp_path, monkeypatch)

    with pytest.raises(_PlacementPruned) as exc:
        finalize_discrete_window(engine, owner)

    assert terminal.eval_telemetry is engine._eval_telemetry
    summary = json.loads((tmp_path / "test_inflation_s5b1_terminal.json").read_text())
    assert summary["status"] == "pruned"
    assert summary["stop_reason"] == "evaluator_pruned"
    assert summary["final_debug"] == exc.value.args[0]
    assert summary["final_debug"]["entered_legalization"] is False


def test_script_module_catches_s5b1_terminal_prune(tmp_path, monkeypatch):
    # Load a separate copy like python -m dreamplace.Placer, without invoking the CLI.
    script_engine = runpy.run_path(placer_module.__file__)["PlacementEngine"]
    engine, owner, terminal = _s5b1_terminal_case(tmp_path, monkeypatch, script_engine)
    engine._run = lambda: finalize_discrete_window(engine, owner)

    result = engine.run()

    assert result["status"] == "pruned"
    assert result == engine.last_run_result == terminal.last_placement_debug_summary


@pytest.mark.parametrize("stage", ["gp", "terminal"])
def test_midplace_handoff_records_prune(tmp_path, monkeypatch, stage):
    engine, owner, _ = _s5b1_terminal_case(tmp_path, monkeypatch)
    engine.params.repair_buffering_midplace_enable = True
    engine.params.with_sta = True
    engine.params.place_io_engine = "ecc"
    engine.params.global_place_flag = 1
    engine.params.global_place_stages = [{"iteration": 1}]
    engine.params.timing_opt_enabled = True
    engine.placedb.rawdb = SimpleNamespace(
        pydb=SimpleNamespace(native_mutation_epoch=0, native_state_dirty=False),
        refresh_generation=0,
    )
    engine.setup_placedb = lambda: None
    engine.placer.alternating_discrete = None
    engine.placer.inflation_s5b1 = owner
    monkeypatch.setattr(
        "dreamplace.ops.placeio_common.physical_mutation.write_native_def", lambda *_: None
    )

    def place():
        if stage == "gp":
            raise _PlacementPruned({"status": "pruned", "stop_reason": "evaluator_pruned"})

    engine.place = place
    result = engine.run()

    handoff = json.loads((tmp_path / "test" / "midplace_handoff.json").read_text())
    assert handoff["status"] == result["status"] == "pruned"
    assert handoff["stop_reason"] == "evaluator_pruned"
    assert handoff["terminal_status"] == ("pruned" if stage == "terminal" else "not_requested")
    assert handoff["failure_stage"] is None
    assert "error" not in handoff


def test_direct_buffer_commit_session_propagates_prune_without_summary(tmp_path, monkeypatch):
    engine = object.__new__(PlacementEngine)
    engine.params = _legalization_params(tmp_path)
    engine.setup_placedb = lambda: None
    monkeypatch.setattr(placer_module, "create_session", DirectBufferCommitSession)
    _request_prune(engine.params.eval_control_path, engine.params.eval_attempt_id)
    engine.place = DiffTelemetry(engine.params, "diff_opt").checkpoint

    result = engine.run()

    assert result == {"status": "pruned", "stop_reason": "evaluator_pruned"}
    assert engine.midplace_repair.record["status"] == "pruned"


def test_repair_buffering_terminal_prune_skips_sta_and_cleanup(tmp_path, monkeypatch):
    params = _legalization_params(tmp_path)
    params.result_dir = str(tmp_path / "repair")
    terminal = _pruned_terminal_placer(params, monkeypatch)
    window = object()
    placer = SimpleNamespace(
        pos=terminal.pos, eval_telemetry=nonlinear._EvalTelemetry(params), inflation_s5b1=window,
    )
    monkeypatch.setattr(
        repair_buffering, "run_repair_buffering_stage", lambda db, **kwargs: {"status": "ok"}
    )

    result = repair_buffering.reenter_after_repair_buffering(placer, params, SimpleNamespace())

    assert result[:2] == (float("inf"), float("inf"))
    assert terminal.eval_telemetry is placer.eval_telemetry
    assert placer.last_placement_debug_summary["status"] == "pruned"
    assert placer.inflation_s5b1 is window


@pytest.mark.parametrize("writer_source", ["previous_placer", "engine", "reuse_only"])
def test_reused_placer_continues_window_telemetry(tmp_path, monkeypatch, writer_source):
    path = tmp_path / "events.jsonl"
    params = SimpleNamespace(timing_opt_flag=0, eval_attempt_id="a", eval_telemetry_path=path)
    clock = iter([100.0, 102.0, 105.0, 106.0])
    monkeypatch.setattr(nonlinear, "time", SimpleNamespace(monotonic=lambda: next(clock)))

    class Placer:
        eval_telemetry = None

        def __init__(self, *_):
            pass

        def run_sta_only(self, params, placedb):
            return 0.0, 0.0, {"wns": 0.0, "tns": 0.0}

        def __call__(self, params, placedb):
            if self.eval_telemetry is None:
                self.eval_telemetry = nonlinear._EvalTelemetry(params)
            self.eval_telemetry.global_step(SimpleNamespace(iteration=0), None, None)
            return 0.0, 0.0, {}

    monkeypatch.setattr(nonlinear, "NonLinearPlace", Placer)
    engine = object.__new__(PlacementEngine)
    engine.params, engine.placedb, engine.placer = params, SimpleNamespace(), None
    engine.last_physical_mutation_backend = SimpleNamespace(refresh=lambda **kwargs: {"status": "ok"})
    engine.place()
    if writer_source == "previous_placer":
        engine._eval_telemetry = None
    else:
        engine.placer.eval_telemetry = None
    if writer_source != "reuse_only":
        refresh_committed_topology(engine, {})

    engine.place(reuse_existing=True)

    assert [(e["seq"], e["elapsed_sec"]) for e in _read_events(path)] == [(0, 2.0), (1, 5.0)]


def test_midplace_restart_continues_event_sequence_and_elapsed_time(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    params = SimpleNamespace(
        timing_opt_flag=0, eval_attempt_id="a", eval_telemetry_path=path
    )
    clock = iter([100.0, 102.0, 105.0, 106.0])
    monkeypatch.setattr(nonlinear, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    iterations = iter([0, 20])

    class Placer:
        def __init__(self, *_):
            pass

        def __call__(self, params, placedb):
            if not hasattr(self, "eval_telemetry"):
                self.eval_telemetry = nonlinear._EvalTelemetry(params)
            iteration = next(iterations)
            self.eval_telemetry.global_step(SimpleNamespace(iteration=iteration), None, None)
            if iteration == 0:
                raise MidplaceRestart
            return 0.0, 0.0, {}

    monkeypatch.setattr(nonlinear, "NonLinearPlace", Placer)
    engine = object.__new__(PlacementEngine)
    engine.params, engine.placedb, engine.placer = params, object(), None

    with pytest.raises(MidplaceRestart):
        engine.place()
    engine.placer = None
    engine.place()

    events = _read_events(path)
    assert [(event["seq"], event["elapsed_sec"], event["progress_value"]) for event in events] == [
        (0, 2.0, 0),
        (1, 5.0, 20),
    ]


def test_openroad_handoff_propagates_prune_without_failing_session(tmp_path, monkeypatch):
    params = _legalization_params(tmp_path)
    params.eval_telemetry_path = tmp_path / "events.jsonl"
    parent_writer = nonlinear._EvalTelemetry(params)
    parent_writer.global_step(SimpleNamespace(iteration=0), None, None)
    rebuilt = _legalization_placer(monkeypatch)
    session = PlacementHandoffSession("test")
    counts = {"nodes": 10, "pins": 20, "nets": 5}

    def mutate(*_):
        _request_prune(params.eval_control_path, params.eval_attempt_id)
        return {
            "mutation_kind": "topology_changed",
            "requires_runtimedb_rebuild": True,
            "post_counts": {**counts, "nodes": 11},
            "post_snapshot_fingerprint": "after",
            "added_buffer_count": 1,
            "removed_buffer_count": 0,
            "surviving_buffer_count": 0,
        }

    class HandoffPlacer(nonlinear.NonLinearPlace):
        def __call__(self, params, placedb):
            return self._execute_openroad_handoff_transaction(
                params, placedb, self.pos[0], {}, {}, {},
            )

    parent = object.__new__(HandoffPlacer)
    parent.pos = rebuilt.pos
    parent.eval_telemetry = parent_writer
    parent._current_placement_counts_for_continuation_seed = lambda db: counts
    parent._restart_after_topology_sync = lambda *args, **kwargs: rebuilt
    engine = object.__new__(PlacementEngine)
    engine.params, engine.placer = params, parent
    engine.placedb = SimpleNamespace(
        handoff_session=session,
        current_topology_counts=lambda: counts,
        current_snapshot_fingerprint=lambda counts: "before",
        _get_openroad_session_identity=lambda: "bridge",
        execute_openroad_handoff=mutate,
    )

    with pytest.raises(_PlacementPruned):
        engine.place(reuse_existing=True)

    assert parent.last_placement_debug_summary["status"] == "pruned"
    assert parent.last_placement_debug_summary["stop_reason"] == "evaluator_pruned"
    assert rebuilt.eval_telemetry is parent_writer
    assert session.status == "active"
    assert session.runtimedb_generation == 1
