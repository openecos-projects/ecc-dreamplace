"""Optional placement sampling; independent of plotting and of the ECC Python package."""

import hashlib
import itertools
import json
import logging
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from dreamplace.cell_padding import left_cell_padding_offset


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
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.writelines(parts)
        os.replace(temporary, path)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _round_dbu(values):
    if not np.isfinite(values).all():
        raise ValueError("nonfinite replay geometry")
    with np.errstate(invalid="raise"):
        return np.rint(values).astype(np.int64)


def _reject_json_constant(value):
    raise ValueError(f"Invalid native replay JSON constant: {value}")


def _parse_json_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Out-of-range native replay JSON number: {value}")
    return number


class PlacementReplayCapture:
    def __init__(self, directory, start_ns):
        self.directory = Path(directory)
        self.start_ns = start_ns
        self.sequence = 0
        self.iteration_samples = 0
        self._last_sampled_iter = 0
        self._last_snapshot = None
        self.interval = int(os.environ.get("ECC_REPLAY_SAMPLE_ITERATIONS", "30"))
        self.max_iteration_samples = int(os.environ.get("ECC_REPLAY_MAX_ITERATION_SAMPLES", "16"))
        if self.interval <= 0 or self.max_iteration_samples <= 0:
            raise ValueError("Replay sampling interval and maximum must be positive")

    def __deepcopy__(self, memo):
        # Sizing copies params, but all copies write to the same capture directory.
        return self

    def due(self, iteration, total_iterations=None):
        if (
            self.directory is None
            or iteration <= 0
            or self.iteration_samples >= self.max_iteration_samples
        ):
            return False

        # A restarted placement window resets spacing while sharing the frame budget.
        last = 0 if iteration < self._last_sampled_iter else self._last_sampled_iter
        half = max(1, self.max_iteration_samples // 2)
        if self.iteration_samples < half:
            gap = self.interval
        elif total_iterations is not None and total_iterations > last:
            remaining_slots = max(1, self.max_iteration_samples - self.iteration_samples)
            gap = max(self.interval * 2, (total_iterations - last) // remaining_slots)
        else:
            gap = self.interval * (1 << min(6, self.iteration_samples - half + 1))
        return iteration - last >= gap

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
            if pos.ndim != 1:
                raise ValueError("invalid placement coordinate vector")
            if not np.isfinite(pos).all():
                raise ValueError("nonfinite placement coordinates")
            # Committed node_x/y exclude virtual fillers; optimizer pos includes them.
            n = len(pos) // 2
            if len(pos) % 2 or n < placedb.num_physical_nodes:
                raise ValueError("invalid placement coordinate vector")
            scale = float(params.scale_factor)
            shift = np.asarray(params.shift_factor)
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("invalid placement scale")
            if shift.shape != (2,) or not np.isfinite(shift).all():
                raise ValueError("invalid placement shift")
            die = np.array([placedb.xl, placedb.yl, placedb.xh, placedb.yh])
            if die.shape != (4,) or not np.isfinite(die).all() or np.any(die[2:] < die[:2]):
                raise ValueError("invalid placement die bounds")
            die = _round_dbu(die / scale + np.tile(shift, 2))
            instance_end = placedb.num_physical_nodes - getattr(placedb, "num_terminal_NIs", 0)
            if not 0 <= instance_end <= placedb.num_physical_nodes:
                raise ValueError("invalid placement instance count")
            pydb = placedb.pydb
            if pydb is None:
                raise ValueError("missing placement PyDB")
            # Use the original master sizes, before padding or congestion inflation.
            widths = np.asarray(pydb.node_size_x)
            heights = np.asarray(pydb.node_size_y)
            names = np.asarray(placedb.node_names)
            if any(values.ndim != 1 or len(values) < instance_end for values in (widths, heights, names)):
                raise ValueError("incomplete placement instance data")
            widths = _round_dbu(widths[:instance_end])
            heights = _round_dbu(heights[:instance_end])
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
            # Working origins include the clearance added around movable nodes.
            # Undo only the active shifts before converting back to DBU.
            dtype = np.result_type(pos.dtype, np.float32)
            x = pos[:instance_end].astype(dtype)
            y = pos[n:n + instance_end].astype(dtype)
            cell_padding_x = left_cell_padding_offset(params)
            if cell_padding_x > 0:
                x[:placedb.num_movable_nodes] += cell_padding_x
            halo_x = getattr(params, "macro_halo_x", 0)
            halo_y = getattr(params, "macro_halo_y", 0)
            if halo_x > 0 and halo_y >= 0 and not getattr(params, "_replay_macro_halo_restored", False):
                x[placedb.movable_macro_idx] += halo_x
                y[placedb.movable_macro_idx] += halo_y
            pin_halo_x = getattr(params, "macro_pin_halo_x", -1)
            pin_halo_y = getattr(params, "macro_pin_halo_y", 0)
            if pin_halo_x >= 0 and (pin_halo_x or pin_halo_y):
                x[placedb.movable_macro_idx] += placedb.is_pin_lower_x * pin_halo_x
                y[placedb.movable_macro_idx] += placedb.is_pin_lower_y * pin_halo_y
            x = _round_dbu(x / scale + shift[0])
            y = _round_dbu(y / scale + shift[1])
            boxes = np.empty((np.count_nonzero(included), 4), dtype=np.int64)
            boxes[:, 0] = x[selected]
            boxes[:, 1] = y[selected]
            np.add(boxes[:, 0], widths[selected], out=boxes[:, 2])
            np.add(boxes[:, 1], heights[selected], out=boxes[:, 3])
            if np.any(boxes[:, 2:] < boxes[:, :2]):
                raise ValueError("out-of-range placement instance bounds")
            names = names[:instance_end][selected]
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
                name = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                objects["inst:" + name] = {"kind": "macro" if is_macro else "instance",
                                           "name": name, "bbox": box.tolist(), "placed": True}
            objects["die"] = {"kind": "die", "name": "placement region", "bbox": die.tolist()}
            frame = {"sequence": self.sequence, "elapsed_ns": elapsed, "scope": scope,
                     "phase": phase, "iteration": iteration,
                     "subflow": "save data" if committed else ("macro placement" if macro else "run placement"),
                     "state_domain": "native_committed" if committed else "algorithm_state",
                     "objects": objects,
                     "metrics": {"sampled_instances": len(objects) - 1, **_sanitize_metrics(metrics)}}
            path = self.directory / f"dp-{self.sequence:06d}.json"
            _write_frame(path, _compact_json(frame))
            self._last_snapshot = snapshot
            if optimizer_step:
                self.iteration_samples += 1
                self._last_sampled_iter = iteration
            self.sequence += 1
        except Exception:
            logging.exception("Replay sampling disabled after capture failure")
            try:
                _write_frame(self.directory / "error.json", '{"error":"placement capture failed"}')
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
        target = getattr(raw_db, "database", None)
        if target is None:
            target = raw_db.module
        api = getattr(target, "ecc", target)
        geometry = api.replay_geometry().strip()
        if not isinstance(json.loads(geometry, parse_constant=_reject_json_constant,
                                     parse_float=_parse_json_float), dict):
            raise ValueError("Native replay geometry must be a JSON object")
        seq = next(_aux_sequence)
        frame = {"sequence": seq, "elapsed_ns": stamp - start_ns,
                 "phase": phase, "subflow": "native commit", "state_domain": "native_committed",
                 "metrics": _sanitize_metrics(metrics)}
        _write_frame(Path(directory) / f"dp-native-{stamp}-{seq}.json",
                     _compact_json(frame)[:-1], ',"objects":', geometry, "}")
        _native_revision += 1
    except Exception:
        _failed_native_run = (directory, start)
        logging.exception("Native optimization Replay capture failed")
        try:
            _write_frame(Path(directory) / "error.json", '{"error":"native optimization capture failed"}')
        except OSError:
            logging.exception("Cannot write Replay failure marker")
