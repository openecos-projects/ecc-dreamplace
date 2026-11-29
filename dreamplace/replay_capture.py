"""Optional placement sampling; independent of plotting and of the ECC Python package."""

import hashlib
import itertools
import json
import logging
import os
import time
from pathlib import Path

import numpy as np


_aux_sequence = itertools.count()
_failed_native_run = None
_native_revision = 0


def _compact_json(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _sanitize_metrics(summary):
    metrics = {}
    for key, value in (summary or {}).items():
        if isinstance(value, np.bool_):
            value = bool(value)
        elif isinstance(value, np.integer):
            value = int(value)
        elif isinstance(value, np.floating):
            value = float(value)
        if isinstance(value, (str, bool, int)) or (
            isinstance(value, float) and np.isfinite(value)
        ):
            metrics[key] = value
    return metrics


def _write_frame(path, *parts):
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.writelines(parts)
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _aux_path(directory, prefix, stamp):
    return Path(directory) / f"{prefix}-{stamp}-{next(_aux_sequence)}.json"


class PlacementReplayCapture:
    def __init__(self, directory, start_ns):
        self.directory = Path(directory)
        self.start_ns = start_ns
        self.sequence = 0
        self.iteration_samples = 0
        self._last_snapshot = None
        self.interval = int(os.environ.get("ECC_REPLAY_SAMPLE_ITERATIONS", "30"))
        self.max_iteration_samples = int(os.environ.get("ECC_REPLAY_MAX_ITERATION_SAMPLES", "20"))
        if self.interval <= 0 or self.max_iteration_samples <= 0:
            raise ValueError("Replay sampling interval and maximum must be positive")

    def __deepcopy__(self, memo):
        # Sizing copies params, but all copies write to the same capture directory.
        return self

    def due(self, iteration, total_iterations=None):
        stride = max(self.interval, (total_iterations or 0) // self.max_iteration_samples)
        return (self.directory is not None and iteration > 0 and iteration % stride == 0
                and self.iteration_samples < self.max_iteration_samples)

    def sample(self, params, placedb, pos, phase, iteration=None, committed=False, metrics=None):
        if self.directory is None:
            return
        optimizer_step = phase == "pre_optimizer_step"
        if optimizer_step and (not iteration or self.iteration_samples >= self.max_iteration_samples):
            return
        try:
            elapsed = time.monotonic_ns() - self.start_ns
            if hasattr(pos, "detach"):
                pos = pos.detach().cpu().numpy()
            pos = np.asarray(pos)
            if not np.isfinite(pos).all():
                raise ValueError("nonfinite placement coordinates")
            # Committed node_x/y exclude virtual fillers; optimizer pos includes them.
            n = len(pos) // 2
            if len(pos) % 2 or n < placedb.num_physical_nodes:
                raise ValueError("invalid placement coordinate vector")
            scale = float(params.scale_factor)
            shift = params.shift_factor
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("invalid placement scale")
            instance_end = placedb.num_physical_nodes - getattr(placedb, "num_terminal_NIs", 0)
            # Use the original master sizes, before padding or congestion inflation.
            widths = np.rint(np.asarray(placedb.pydb.node_size_x)[:instance_end]).astype(np.int64)
            heights = np.rint(np.asarray(placedb.pydb.node_size_y)[:instance_end]).astype(np.int64)
            included = (widths > 0) & (heights > 0)
            blockage_end = placedb.fixed_slice.stop
            included[max(0, blockage_end - placedb.num_place_blockages):blockage_end] = False
            macros = np.zeros(instance_end, dtype=bool)
            if placedb.node_is_hard_macro is not None:
                count = min(instance_end, len(placedb.node_is_hard_macro))
                macros[:count] = placedb.node_is_hard_macro[:count]
            macro = bool(getattr(params, "macro_only", False))
            if macro:
                included &= macros
            scope = "macros" if macro else "instances"

            # A full-chip capture commonly includes every instance. Keep array views
            # in that case, particularly for the fixed-width byte-string names.
            selected = slice(None) if included.all() else included
            x = np.rint(pos[:instance_end] / scale + shift[0]).astype(np.int64)
            y = np.rint(pos[n:n + instance_end] / scale + shift[1]).astype(np.int64)
            boxes = np.empty((np.count_nonzero(included), 4), dtype=np.int64)
            boxes[:, 0] = x[selected]
            boxes[:, 1] = y[selected]
            np.add(boxes[:, 0], widths[selected], out=boxes[:, 2])
            np.add(boxes[:, 1], heights[selected], out=boxes[:, 3])
            die = np.rint(np.array([placedb.xl, placedb.yl, placedb.xh, placedb.yh]) / scale
                          + [*shift, *shift]).astype(np.int64)
            names = np.asarray(placedb.node_names)[:instance_end][selected]
            kinds = macros[selected]
            digest = hashlib.blake2b(boxes)
            digest.update(die)
            digest.update(np.ascontiguousarray(names))
            digest.update(kinds)
            # An intervening native transaction can replace the publisher's geometry.
            snapshot = (scope, _native_revision, digest.digest())
            if snapshot == self._last_snapshot:
                return
            objects = {}
            for raw, is_macro, box in zip(names, kinds, boxes):
                name = raw.decode() if isinstance(raw, bytes) else str(raw)
                objects["inst:" + name] = {"kind": "macro" if is_macro else "instance",
                                           "name": name, "bbox": box.tolist(), "placed": True}
            objects["die"] = {"kind": "die", "name": "placement region", "bbox": die.tolist()}
            frame = {"sequence": self.sequence, "elapsed_ns": elapsed, "scope": scope,
                     "phase": phase, "iteration": iteration,
                     "subflow": "save data" if committed else ("macro placement" if macro else "run placement"),
                     "state_domain": "native_committed" if committed else "algorithm_state",
                     "objects": objects, "metrics": {"sampled_instances": len(objects)-1, **(metrics or {})}}
            path = self.directory / f"dp-{self.sequence:06d}.json"
            _write_frame(path, _compact_json(frame))
            self._last_snapshot = snapshot
            if optimizer_step:
                self.iteration_samples += 1
            self.sequence += 1
        except Exception:
            logging.exception("Replay sampling disabled after capture failure")
            try:
                (self.directory / "error.json").write_text('{"error":"placement capture failed"}')
            except OSError:
                logging.exception("Cannot write Replay failure marker")
            self.directory = None


def initialize(params):
    params._replay_capture = None
    directory = os.environ.get("ECC_REPLAY_CAPTURE_DIR")
    start = os.environ.get("ECC_REPLAY_START_NS")
    if directory and start:
        try:
            params._replay_capture = PlacementReplayCapture(directory, int(start))
        except (ValueError, OSError):
            logging.exception("Replay initialization disabled")


def capture(params, placedb, pos, phase, iteration=None, committed=False):
    recorder = getattr(params, "_replay_capture", None)
    if recorder is not None:
        recorder.sample(params, placedb, pos, phase, iteration, committed)


def due(params, iteration, total_iterations=None):
    recorder = getattr(params, "_replay_capture", None)
    return recorder is not None and recorder.due(iteration, total_iterations)


def capture_native_backend(raw_db, phase, metrics=None):
    """Capture accepted native master/topology transactions without virtual positions."""
    global _failed_native_run, _native_revision
    directory = os.environ.get("ECC_REPLAY_CAPTURE_DIR")
    start = os.environ.get("ECC_REPLAY_START_NS")
    if not directory or not start or (directory, start) == _failed_native_run:
        return
    try:
        start_ns = int(start)
    except ValueError:
        return
    try:
        stamp = time.monotonic_ns()
        module = raw_db.module
        api = getattr(module, "ecc", module)
        geometry = api.replay_geometry().strip()
        if not (geometry.startswith("{") and geometry.endswith("}")):
            raise ValueError("Native replay geometry must be a JSON object")
        frame = {"sequence": stamp, "elapsed_ns": stamp - start_ns,
                 "phase": phase, "subflow": "native commit", "state_domain": "native_committed",
                 "metrics": _sanitize_metrics(metrics)}
        _write_frame(_aux_path(directory, "dp-native", stamp),
                     _compact_json(frame)[:-1], ',"objects":', geometry, "}")
        _native_revision += 1
    except Exception:
        _failed_native_run = (directory, start)
        logging.exception("Native optimization Replay capture failed")
        try:
            (Path(directory) / "error.json").write_text('{"error":"native optimization capture failed"}')
        except OSError:
            logging.exception("Cannot write Replay failure marker")


def capture_decision(params, phase, summary):
    """Record evaluated virtual decisions without publishing candidate geometry."""
    recorder = getattr(params, "_replay_capture", None)
    if recorder is None or recorder.directory is None:
        return
    try:
        stamp = time.monotonic_ns()
        scalar = _sanitize_metrics(summary)
        rounds = (summary or {}).get("rounds")
        if isinstance(rounds, (list, tuple)):
            scalar["evaluated_rounds"] = len(rounds)
        frame = {"sequence": stamp, "elapsed_ns": stamp - recorder.start_ns,
                 "phase": phase, "subflow": "optimization decisions", "scope": "patch",
                 "state_domain": "analysis_state", "objects": {}, "metrics": scalar}
        _write_frame(_aux_path(recorder.directory, "decision", stamp), _compact_json(frame))
    except Exception:
        logging.exception("Replay decision capture failed")
        try:
            (recorder.directory / "error.json").write_text('{"error":"decision capture failed"}')
        except OSError:
            logging.exception("Cannot write Replay failure marker")
        recorder.directory = None
