"""Attempt-fenced control and standalone differential timing telemetry."""

import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


def prune_requested(path, attempt_id):
    if not path or not attempt_id:
        return False
    try:
        signal = json.loads(Path(path).read_bytes())
    except (OSError, ValueError):
        return False
    return (
        isinstance(signal, dict)
        and signal.get("attempt_id") == attempt_id
        and signal.get("action", "prune") == "prune"
        and signal.get("schema_version", 1) == 1
        and signal.get("requested_by") in ("agent", "live_guard", "user", "orchestrator")
        and all(
            isinstance(signal.get(key), str)
            for key in ("requested_at_utc", "reason_code", "summary")
        )
    )


class EvaluatorPruned(Exception):
    def __init__(self, summary=None):
        super().__init__(summary)
        self.summary = summary

    def result(self):
        return self.summary or {"status": "pruned", "stop_reason": "evaluator_pruned"}


class DiffTelemetry:
    def __init__(self, params, step):
        path = getattr(params, "eval_telemetry_path", None)
        self.path = Path(path) if path else None
        self.control_path = getattr(params, "eval_control_path", None)
        self.attempt_id = getattr(params, "eval_attempt_id", None)
        self.step = getattr(params, "eval_step", step)
        self.started = time.monotonic()
        self.seq = 0
        self.phase = ""

    def checkpoint(self):
        if prune_requested(self.control_path, self.attempt_id):
            raise EvaluatorPruned

    def emit(self, model, pos, wns, tns, *, unit="round", progress=0):
        if self.path is None or not self.attempt_id:
            return
        timing_op = model.op_collections.timing_propagation_op
        with torch.no_grad():
            hpwl = float(model.op_collections.hpwl_op(pos))
            leakage = model.get_total_leakage()
        slew = timing_op.last_total_slew_violation
        cap = timing_op.last_total_cap_violation
        metrics = {
            "wns_ns": None if wns is None else float(wns) / 1000.0,
            "tns_ns": None if tns is None else float(tns) / 1000.0,
            "slew_ns": None if slew is None else float(slew),
            "cap_ff": None if cap is None else float(cap) * 1000.0,
            "leakage": leakage,
            "hpwl_dbu": hpwl,
        }
        has_nan = False
        for name, value in metrics.items():
            if value is not None and not math.isfinite(value):
                metrics[name] = None
                has_nan = True
        event = {
            "schema_version": 1,
            "attempt_id": self.attempt_id,
            "seq": self.seq,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "step": self.step,
            "tool": "dreamplace",
            "fidelity": "F2",
            "phase_name": self.phase if unit != "sta" else "terminal_sta",
            "progress_unit": unit,
            "progress_value": progress,
            "elapsed_sec": time.monotonic() - self.started,
            "metrics": metrics,
            "health_flags": {"has_nan": has_nan},
        }
        try:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
        except OSError:
            logging.warning("Could not write differential timing telemetry", exc_info=True)
            self.path = None
        else:
            self.seq += 1

    def after_geometry_refresh(self, model, pos, phase_index):
        self.checkpoint()
        if self.path is not None and self.attempt_id:
            with torch.no_grad():
                wns, tns, _, _ = model.timing_obj(pos.detach(), surrogate_mode="lut_only")
            self.emit(model, pos, wns, tns, unit="phase", progress=phase_index)
        self.checkpoint()

    def terminal(self, placer):
        self.checkpoint()
        if self.path is None or not self.attempt_id:
            return
        timing = placer.last_timing_metrics
        self.emit(
            placer.last_global_place_model,
            placer.pos[0],
            timing["wns"],
            timing["tns"],
            unit="sta",
        )
        self.checkpoint()
