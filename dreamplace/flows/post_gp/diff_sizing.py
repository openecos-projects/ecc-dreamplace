"""Standalone diff-sizing with selectable placement/GR RC."""


import copy
import json
import math
import time
from pathlib import Path
from dreamplace.flows.config.specs import TimingCoefficients
from dreamplace.flows.config.specs import DiffSizingFlowSpec, parse_diff_sizing_flows
from dreamplace.flows.discrete.owner import DiscreteTimingOwner
from dreamplace.eval_telemetry import DiffTelemetry, EvaluatorPruned
from dreamplace.ops.routability.cooptimization_area import SizingWindowGeometry


__all__ = [
    "DiffSizingController",
    "run_diff_sizing",
]


_COEFFICIENT_FIELDS = {
    "wns": "timing_wns_coeff",
    "tns": "timing_tns_coeff",
    "slew": "timing_slew_weight",
    "cap": "timing_cap_weight",
}


def _stage_rounds(params):
    stages = list(getattr(params, "global_place_stages", None) or ())
    if not stages or not isinstance(stages[0], dict):
        return 0
    try:
        return int(stages[0].get("iteration", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _legacy_phase(params, rounds=None):
    return DiffSizingFlowSpec(
        action="quad",
        rounds=_stage_rounds(params) if rounds is None else int(rounds),
        coefficients=TimingCoefficients(
            wns=float(getattr(params, "timing_wns_coeff", 500.0)),
            tns=float(getattr(params, "timing_tns_coeff", 5.0)),
            slew=float(getattr(params, "timing_slew_weight", 1.0)),
            cap=float(getattr(params, "timing_cap_weight", 1.0)),
        ),
        selection_percent=float(
            getattr(
                params,
                "discrete_gradient_topk_shared_budget_percent",
                1.0,
            )
        ),
    )


def _resolve_phases(params):
    flows = parse_diff_sizing_flows(
        getattr(params, "diff_sizing_optimization_flows", None)
    )
    return (flows if flows is not None else (_legacy_phase(params),))


def _validate_action_profile(params):
    mode = str(
        getattr(params, "timing_action_gradient_mode", "lut_action")
        or "lut_action"
    )
    if mode != "lut_action":
        raise ValueError("diff_sizing action path requires timing_action_gradient_mode=lut_action")
    if str(getattr(params, "flow_kind", "")) != "sizing":
        raise ValueError("diff_sizing action path requires flow_kind=sizing")
    timing_rc_mode = str(getattr(params, "timing_rc_mode", "gr") or "gr")
    if timing_rc_mode not in {"placement", "gr", "spef"}:
        raise ValueError(
            "diff_sizing action path requires timing_rc_mode=placement, gr, or spef"
        )
    if str(getattr(params, "placement_sizing_mode", "")) != "size_only":
        raise ValueError("diff_sizing action path requires placement_sizing_mode=size_only")
    if int(getattr(params, "diff_sizing_continuous_steps", 0) or 0) != 0:
        raise ValueError(
            "lut_action standalone diff_sizing requires "
            "diff_sizing_continuous_steps=0"
        )
    phases = _resolve_phases(params)
    rounds = sum(spec.rounds for spec in phases)
    if rounds <= 0:
        raise ValueError("diff_sizing action path requires a positive stage iteration count")
    return phases


def _build_timing_model(engine):
    """Build the zero-iteration timing model without moving placement cells."""

    params = engine.params
    saved = {
        "flow_kind": params.flow_kind,
        "global_place_flag": params.global_place_flag,
        "legalize_flag": params.legalize_flag,
        "detailed_place_flag": params.detailed_place_flag,
        "global_place_stages": copy.deepcopy(params.global_place_stages),
        "timing_surrogate_mode": getattr(params, "timing_surrogate_mode", None),
        "build_model_only": getattr(params, "build_model_only", False),
    }
    stages = copy.deepcopy(params.global_place_stages)
    for stage in stages:
        stage["iteration"] = 0
    params.global_place_stages = stages
    params.flow_kind = "placement"
    params.global_place_flag = 1
    params.legalize_flag = 0
    params.detailed_place_flag = 0
    params.timing_surrogate_mode = "lut_only"
    params.build_model_only = True
    try:
        engine.place()
    finally:
        for name, value in saved.items():
            setattr(params, name, value)
    model = getattr(engine.placer, "last_global_place_model", None)
    if model is None:
        raise RuntimeError("diff_sizing did not construct a timing model")
    if getattr(engine.placedb, "gr_sizing", None) is None:
        engine.placer._refresh_live_timing_topology(
            engine.placer.data_collections.pos[0]
        )
    return model


def _legalize_and_measure(engine, params, telemetry=None):
    """Legalize the committed masters and refresh terminal timing."""

    from dreamplace.NonLinearPlace import NonLinearPlace

    telemetry = telemetry or getattr(engine, "_eval_telemetry", None)
    terminal_params = copy.deepcopy(params)
    terminal_params.flow_kind = "placement"
    terminal_params.placement_sizing_mode = "place_only"
    terminal_params.sizing_parameterization = "logits"
    terminal_params.global_place_flag = 0
    terminal_params.legalize_flag = 1
    terminal_params.detailed_place_flag = 0
    terminal_params.differentiable_timing_obj = 0
    terminal_params.diff_timing_driven_placement = 0
    terminal_params.timing_opt_enabled = 0
    terminal_params.timing_action_gradient_mode = "off"
    terminal_params.eval_telemetry_path = None
    terminal_params.timing_surrogate_mode = "lut_only"
    terminal_params.result_dir = str(Path(params.result_dir) / "terminal")
    Path(terminal_params.result_dir).mkdir(parents=True, exist_ok=True)

    if telemetry is not None:
        telemetry.checkpoint()
    engine.placedb.cooptimization_geometry = None
    placer = NonLinearPlace(terminal_params, engine.placedb, None)
    engine.placer = placer
    preserve_routed_placement = (
        str(getattr(params, "timing_rc_mode", "")) == "spef"
        and bool(placer.op_collections.legality_check_op(placer.pos[0]))
    )
    if preserve_routed_placement:
        engine.rsmt = -1.0
        engine.hpwl = float(
            placer.op_collections.hpwl_op(placer.pos[0]).detach().cpu().item()
        )
    else:
        engine.rsmt, engine.hpwl, engine.metrics = placer(terminal_params, engine.placedb)
        summary = getattr(placer, "last_placement_debug_summary", None)
        if summary and summary.get("status") == "pruned":
            raise EvaluatorPruned
        if not placer.op_collections.legality_check_op(placer.pos[0]):
            raise RuntimeError("diff_sizing terminal placement is not legal")
    if telemetry is not None:
        telemetry.checkpoint()
    _, _, engine.metrics = placer.run_sta_only(terminal_params, engine.placedb)
    if telemetry is not None:
        telemetry.terminal(placer)
    timing = engine.metrics["timing_stage_summary"]["sta"]
    if not all(math.isfinite(float(timing[key])) for key in ("wns", "tns")):
        raise RuntimeError("diff_sizing terminal STA produced non-finite WNS/TNS")
    return dict(timing)


class DiffSizingController:
    """Run one fixed-budget sizing phase from the four-action backward."""

    def __init__(self, params, placedb, data, ops, refresh_topology, *, telemetry=None):
        self.params = params
        self.placedb = placedb
        self.data = data
        self.ops = ops
        self.owner = DiscreteTimingOwner(
            params,
            placedb,
            data,
            ops,
            refresh_topology,
            refresh_candidates_after_sizing=False,
        )
        self.telemetry = telemetry or DiffTelemetry(params, "diff_sizing")
        self.owner.eval_telemetry = self.telemetry

    def run(self, model, pos, phases):
        if isinstance(phases, int):
            phases = (_legacy_phase(self.params, phases),)
        phases = tuple(phases)
        if not phases:
            raise ValueError("diff_sizing requires at least one action phase")
        started_at = time.perf_counter()
        phase_records = []
        all_rounds = []
        geometry = SizingWindowGeometry(self.data, self.placedb, pos)
        for index, spec in enumerate(phases, 1):
            self.telemetry.checkpoint()
            self.telemetry.phase = f"{spec.action}_{index}"
            previous_rounds = getattr(self.params, "timing_opt_sizing_rounds", None)
            previous_percent = getattr(
                self.params,
                "discrete_gradient_topk_shared_budget_percent",
                None,
            )
            previous_coefficients = {
                name: getattr(model, field, None)
                for name, field in _COEFFICIENT_FIELDS.items()
            }
            previous_hold_objective = getattr(model, "hold_objective", None)
            self.params.timing_opt_sizing_rounds = int(spec.rounds)
            self.params.discrete_gradient_topk_shared_budget_percent = float(
                spec.selection_percent
            )
            try:
                for name, field in _COEFFICIENT_FIELDS.items():
                    setattr(model, field, float(getattr(spec.coefficients, name)))
                if previous_hold_objective is None and (
                    spec.coefficients.hold_wns or spec.coefficients.hold_tns
                ):
                    raise ValueError(
                        "nonzero diff_sizing hold weights require timing_hold_enabled"
                    )
                if previous_hold_objective is not None:
                    from dataclasses import replace

                    model.hold_objective = replace(
                        previous_hold_objective,
                        wns=float(spec.coefficients.hold_wns),
                        tns=float(spec.coefficients.hold_tns),
                    )
                with self.owner.electrical_window():
                    phase_sizing = self.owner.run_sizing(
                        model,
                        pos,
                        geometry,
                        self.owner.capacity,
                        action_mask=spec.action_mask,
                    )
                    self.telemetry.checkpoint()
                    if index < len(phases):
                        self.telemetry.after_geometry_refresh(model, pos, index)
            finally:
                if previous_rounds is None:
                    if hasattr(self.params, "timing_opt_sizing_rounds"):
                        delattr(self.params, "timing_opt_sizing_rounds")
                else:
                    self.params.timing_opt_sizing_rounds = previous_rounds
                if previous_percent is None:
                    if hasattr(
                        self.params,
                        "discrete_gradient_topk_shared_budget_percent",
                    ):
                        delattr(
                            self.params,
                            "discrete_gradient_topk_shared_budget_percent",
                        )
                else:
                    self.params.discrete_gradient_topk_shared_budget_percent = (
                        previous_percent
                    )
                for name, field in _COEFFICIENT_FIELDS.items():
                    setattr(model, field, previous_coefficients[name])
                model.hold_objective = previous_hold_objective
            for record in phase_sizing.get("rounds", ()) or ():
                record["phase"] = index
                record["phase_action"] = spec.action
                all_rounds.append(record)
            phase_records.append(
                {
                    "phase": index,
                    "action": spec.action,
                    "rounds": int(spec.rounds),
                    "selection_percent": float(spec.selection_percent),
                    "coefficients": spec.coefficients.to_dict(),
                    "sizing": phase_sizing,
                }
            )
        sizing = dict(phase_records[-1]["sizing"])
        sizing["phases"] = phase_records
        sizing["phase_count"] = len(phase_records)
        sizing["rounds"] = all_rounds
        sizing["total_rounds"] = sum(spec.rounds for spec in phases)
        sizing["best_phase"] = len(phase_records)
        sizing["initial_objective"] = phase_records[0]["sizing"]["initial_objective"]
        sizing["best_objective"] = phase_records[-1]["sizing"]["best_objective"]
        sizing["run_sizing_ms"] = float(
            (time.perf_counter() - started_at) * 1000.0
        )
        # Match the diff_opt phase boundary: publish the restored footprint
        # before the native master transaction so downstream geometry and
        # timing see the same state that produced ``sizing``.
        self.telemetry.checkpoint()
        self.owner.publish_geometry(model)
        self.telemetry.after_geometry_refresh(model, pos, len(phases))
        sizing_commit = self.owner.sync_native_sizing()
        return {
            "sizing": sizing,
            "sizing_commit": sizing_commit,
        }


def _sync_committed_sizing_inplace(engine, sizing_commit):
    """Sync native PyPlaceDB carrier, sparse view, and pin offsets without rebuilding STA."""
    import numpy as np

    placedb = engine.placedb
    rawdb = getattr(placedb, "rawdb", None)
    pydb = getattr(rawdb, "pydb", None)
    pin_offsets_synced = False
    if pydb is not None:
        placedb.pydb = pydb
        if hasattr(placedb, "sparse_timing_view") or hasattr(rawdb, "sparse_timing_view"):
            placedb.sparse_timing_view = getattr(
                rawdb, "sparse_timing_view", getattr(pydb, "sparse_timing_view", None)
            )
        scale = float(getattr(engine.params, "scale_factor", 1.0) or 1.0)
        for field in ("pin_offset_x", "pin_offset_y"):
            dst = getattr(placedb, field, None)
            src = getattr(pydb, field, None)
            if isinstance(dst, np.ndarray) and src is not None and len(src) == len(dst):
                dst[:] = np.asarray(src, dtype=dst.dtype) * scale
                pin_offsets_synced = True
        try:
            pydb.native_state_dirty = False
        except AttributeError:
            pass
    return {
        "status": "skipped",
        "reason": "inplace_sizing_sync",
        "refresh_mode": "inplace",
        "rebuild_mode": "none",
        "accepted_count": int(sizing_commit.get("accepted_count", 0) or 0),
        "pin_offsets_synced": pin_offsets_synced,
    }


def _write_summary(params, payload):
    result_dir = Path(params.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / "diff_sizing_summary.json"
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, default=str)
        stream.write("\n")
    return path


def run_diff_sizing(engine):
    """Run standalone diff-sizing through the opt-in four-action controller."""

    telemetry = DiffTelemetry(engine.params, "diff_sizing")
    try:
        return _run_diff_sizing(engine, telemetry)
    except EvaluatorPruned as exc:
        engine.last_run_result = exc.result()
        return engine.last_run_result


def _run_diff_sizing(engine, telemetry):
    telemetry.checkpoint()
    started_at = time.perf_counter()
    params = engine.params
    phases = _validate_action_profile(params)
    rounds = sum(spec.rounds for spec in phases)
    timing_rc_mode = str(getattr(params, "timing_rc_mode", "gr") or "gr")
    previous_rounds = getattr(params, "timing_opt_sizing_rounds", None)
    params.timing_opt_sizing_rounds = rounds

    try:
        engine.setup_placedb()
        if (
            timing_rc_mode in {"gr", "spef"}
            and getattr(engine.placedb, "gr_sizing", None) is None
        ):
            raise RuntimeError(
                "diff_sizing action path requires an initialized "
                f"{timing_rc_mode.upper()} timing session"
            )

        telemetry.checkpoint()
        model = _build_timing_model(engine)
        telemetry.checkpoint()
        data = engine.placer.data_collections
        ops = engine.placer.op_collections
        pos = data.pos[0]
        controller = DiffSizingController(
            params,
            engine.placedb,
            data,
            ops,
            engine.placer._refresh_live_timing_topology,
        )
        controller.telemetry = telemetry
        if hasattr(controller, "owner"):
            controller.owner.eval_telemetry = telemetry
        operation = controller.run(model, pos, phases)
        telemetry.checkpoint()
        refresh = _sync_committed_sizing_inplace(
            engine,
            operation["sizing_commit"],
        )

        missing = object()
        previous_telemetry = getattr(engine, "_eval_telemetry", missing)
        engine._eval_telemetry = telemetry
        try:
            terminal_timing = _legalize_and_measure(engine, params)
        finally:
            if previous_telemetry is missing:
                del engine._eval_telemetry
            else:
                engine._eval_telemetry = previous_telemetry
        params.timing_action_gradient_mode = "off"
        try:
            result = {
                "status": "ok",
                "flow_kind": "sizing",
                "rsmt": engine.rsmt,
                "hpwl": engine.hpwl,
                "density": float(getattr(params, "target_density", 0.0) or 0.0),
                "iteration": rounds,
                "objective": -1,
                "overflow": -1,
                "max_density": -1,
                "diff_sizing": {
                    "mode": "lut_action",
                    "rounds": rounds,
                    "sizing": operation["sizing"],
                    "sizing_commit": operation["sizing_commit"],
                    "refresh": refresh,
                    "terminal_timing": terminal_timing,
                    "phase_count": operation["sizing"].get("phase_count"),
                    "phases": operation["sizing"].get("phases"),
                    "timing_rc_mode": timing_rc_mode,
                    "action_gradient_mode": "lut_action",
                    "run_sizing_ms": float(
                        (time.perf_counter() - started_at) * 1000.0
                    ),
                },
            }
            if (
                timing_rc_mode == "gr"
                and bool(getattr(params, "diff_sizing_terminal_gr_sta_enabled", 0))
            ):
                from dreamplace.flows.post_gp.rc_sizing import finalize_gr_sizing

                telemetry.checkpoint()
                final = finalize_gr_sizing(engine, result)
                telemetry.checkpoint()
            else:
                final = dict(result)
                if timing_rc_mode == "placement":
                    reason = "diff_sizing_timing_rc_mode_placement"
                elif timing_rc_mode == "spef":
                    reason = "diff_sizing_timing_rc_mode_spef"
                else:
                    reason = "diff_sizing_terminal_gr_sta_disabled"
                final["gr_sizing"] = {
                    "status": "skipped",
                    "reason": reason,
                    "terminal_gr_sta_enabled": False,
                }
        finally:
            params.timing_action_gradient_mode = "lut_action"

        summary_path = _write_summary(
            params,
            {
                **result["diff_sizing"],
                "artifact": "diff_sizing",
                "artifact_version": 1,
                "status": final.get("status"),
                "final_timing": (
                    final.get("gr_sizing", {}).get("terminal_timing")
                    or terminal_timing
                ),
                "gr_sizing_artifact": final.get("gr_sizing_artifact"),
            },
        )
        final["diff_sizing_summary_path"] = str(summary_path)
        engine.last_run_result = final
        return final
    finally:
        if previous_rounds is not None:
            params.timing_opt_sizing_rounds = previous_rounds
