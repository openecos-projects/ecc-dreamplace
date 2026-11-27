"""Coordinate capture tests; no CUDA, solver, or rasterization is required."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from dreamplace.replay_capture import PlacementReplayCapture, capture_decision, capture_native_backend


class ReplayCaptureTest(unittest.TestCase):
    def test_native_capture_requires_valid_start(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ECC_REPLAY_CAPTURE_DIR": tmp}):
            raw_db = Mock()
            for start in (None, "", "invalid"):
                with self.subTest(start=start):
                    if start is None:
                        os.environ.pop("ECC_REPLAY_START_NS", None)
                    else:
                        os.environ["ECC_REPLAY_START_NS"] = start
                    capture_native_backend(raw_db, "commit")
                    self.assertEqual(list(Path(tmp).iterdir()), [])
                    raw_db.module.ecc.replay_geometry.assert_not_called()

    def test_aux_frames_sanitize_metrics_and_survive_identical_timestamps(self):
        metrics = {"count": np.int64(7), "score": np.float32(1.5), "accepted": np.bool_(True),
                   "label": "ok", "nan": float("nan"), "positive": np.float32(np.inf),
                   "negative": -np.inf, "array": np.array([2]), "rounds": [1, 2]}
        expected = {"count": 7, "score": 1.5, "accepted": True, "label": "ok"}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"ECC_REPLAY_CAPTURE_DIR": tmp, "ECC_REPLAY_START_NS": "10"}
        ), patch("dreamplace.replay_capture.time.monotonic_ns", return_value=20):
            params = SimpleNamespace(_replay_capture=PlacementReplayCapture(tmp, 10))
            raw_db = SimpleNamespace(module=SimpleNamespace(replay_geometry=lambda: "{}"))
            for phase, summary in (("first", metrics), ("second", None)):
                capture_native_backend(raw_db, phase, summary)
                capture_decision(params, phase, summary)
            for prefix, extra in (("dp-native", {}), ("decision", {"evaluated_rounds": 2})):
                paths = list(Path(tmp).glob(f"{prefix}-20-*.json"))
                self.assertEqual(len(paths), 2)
                frames = [json.loads(path.read_text()) for path in paths]
                by_phase = {frame["phase"]: frame["metrics"] for frame in frames}
                self.assertEqual(by_phase, {"first": {**expected, **extra}, "second": {}})
                self.assertIs(by_phase["first"]["accepted"], True)
            self.assertEqual(len(list(Path(tmp).iterdir())), 4)

    def test_failed_aux_replace_removes_temporary(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, "replace", side_effect=OSError):
            params = SimpleNamespace(_replay_capture=PlacementReplayCapture(tmp, 10))
            with self.assertLogs(level="ERROR"):
                capture_decision(params, "decision", {})
            self.assertEqual(list(Path(tmp).iterdir()), [Path(tmp) / "error.json"])

    def test_apply_uses_native_refresh_geometry_after_sizing(self):
        from dreamplace.macroPlaceDB import MacroPlaceDB

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"ECC_REPLAY_CAPTURE_DIR": tmp, "ECC_REPLAY_START_NS": "0"}
        ):
            recorder = PlacementReplayCapture(tmp, 0)
            params = SimpleNamespace(_replay_capture=recorder, placement_sizing_mode="joint",
                                     place_io_engine="ecc", scale_factor=0.5, shift_factor=[100, 200])
            bbox = [100, 200, 110, 220]
            events = []
            raw_db = SimpleNamespace(timing_enabled=True, module=SimpleNamespace(
                replay_geometry=lambda: json.dumps({"inst:a": {"bbox": bbox}})))

            def size():
                events.append("size")
                bbox[2:] = [130, 240]
                capture_native_backend(raw_db, "sizing_committed")
                return {"ok": True, "accepted_count": 1, "requested_count": 1}

            def place(x, y, refresh_parasitics):
                events.append("place")
                width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
                bbox[:] = [int(x[0]), int(y[0]), int(x[0]) + width, int(y[0]) + height]

            def refresh(refresh_mode, rebuild_mode):
                events.append("refresh")
                capture_native_backend(raw_db, "topology_refresh_complete")

            db = SimpleNamespace(rawdb=raw_db, num_movable_nodes=1, node_x=np.zeros(1), node_y=np.zeros(1),
                                 write_sizing_back=size, write_placement_back=place, refresh_from_ecc_backend=refresh)
            with patch.object(recorder, "sample") as sample:
                MacroPlaceDB.apply(db, params, [5], [15])
                sample.assert_not_called()
                self.assertEqual(events, ["size", "place", "refresh"])
                frames = [json.loads(path.read_text()) for path in Path(tmp).glob("dp-native-*.json")]
                self.assertEqual({f["phase"]: f["objects"]["inst:a"]["bbox"] for f in frames}, {
                    "sizing_committed": [100, 200, 130, 240],
                    "topology_refresh_complete": [110, 230, 140, 270],
                })

                params.placement_sizing_mode = "place_only"
                MacroPlaceDB.apply(db, params, [6], [16])
                sample.assert_called_once()
                self.assertEqual(sample.call_args.args[3], "native_writeback")
                self.assertEqual(sample.call_args.kwargs, {"committed": True})
                self.assertEqual(events, ["size", "place", "refresh", "place"])

    def test_optimizer_and_committed_vectors_exclude_fillers_and_preserve_dbu(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = PlacementReplayCapture(tmp, time.monotonic_ns())
            params = SimpleNamespace(scale_factor=0.5, shift_factor=[100, 200], macro_only=False)
            db = SimpleNamespace(num_physical_nodes=2, node_names=[b'a', b'm'], node_is_hard_macro=[False, True],
                                 num_place_blockages=0, fixed_slice=slice(1, 2),
                                 pydb=SimpleNamespace(node_size_x=[10, 40], node_size_y=[20, 50]),
                                 xl=0, yl=0, xh=100, yh=100)
            capture.sample(params, db, np.array([5, 10, 999, 15, 20, 999]), 'iteration')
            capture.sample(params, db, np.array([5, 10, 15, 20]), 'writeback', committed=True)
            frames = [json.loads(p.read_text()) for p in sorted(Path(tmp).glob('*.json'))]
            expected = {
                'inst:a': {'kind': 'instance', 'name': 'a', 'bbox': [110, 230, 120, 250], 'placed': True},
                'inst:m': {'kind': 'macro', 'name': 'm', 'bbox': [120, 240, 160, 290], 'placed': True},
                'die': {'kind': 'die', 'name': 'placement region', 'bbox': [100, 200, 300, 400]},
            }
            self.assertEqual([frame['objects'] for frame in frames], [expected, expected])
            self.assertLessEqual(frames[0]['elapsed_ns'], frames[1]['elapsed_ns'])
            self.assertEqual(frames[1]['state_domain'], 'native_committed')

    def test_solver_blockages_and_zero_area_terminals_are_not_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = PlacementReplayCapture(tmp, time.monotonic_ns())
            params = SimpleNamespace(scale_factor=1, shift_factor=[0, 0], macro_only=False)
            db = SimpleNamespace(num_physical_nodes=3, node_names=[b'a', b'obstacle', b'port'],
                                 node_is_hard_macro=[False, False, False],
                                 num_place_blockages=1, fixed_slice=slice(1, 2), num_terminal_NIs=1,
                                 pydb=SimpleNamespace(node_size_x=[10, 40, 8], node_size_y=[20, 50, 8]),
                                 xl=0, yl=0, xh=100, yh=100)
            capture.sample(params, db, np.array([5, 10, 20, 15, 20, 30]), 'iteration')
            frame = json.loads((Path(tmp) / 'dp-000000.json').read_text())
            self.assertEqual(set(frame['objects']), {'inst:a', 'die'})


if __name__ == '__main__':
    unittest.main()
