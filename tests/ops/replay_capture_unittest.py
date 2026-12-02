"""Coordinate capture tests; no CUDA, solver, or rasterization is required."""
import copy
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from dreamplace.replay_capture import PlacementReplayCapture, capture_native_backend


class ReplayCaptureTest(unittest.TestCase):
    def make_placement(self, directory):
        recorder = PlacementReplayCapture(directory, 10)
        params = SimpleNamespace(scale_factor=1, shift_factor=[0, 0], _replay_capture=recorder)
        db = SimpleNamespace(num_physical_nodes=1, node_names=[b'a'], node_is_hard_macro=[True],
                             num_place_blockages=0, fixed_slice=slice(1, 1),
                             pydb=SimpleNamespace(node_size_x=[3.5], node_size_y=[2.5]),
                             xl=0, yl=0, xh=100, yh=100)
        return recorder, params, db

    def test_deepcopy_shares_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder, params, db = self.make_placement(tmp)
            copied = copy.deepcopy(params)
            self.assertIs(copied._replay_capture, recorder)
            for x, owner in enumerate((params, copied, params)):
                owner._replay_capture.sample(owner, db, [x, 0], "placement")
            for x in range(3):
                frame = json.loads((Path(tmp) / f"dp-{x:06d}.json").read_text())
                self.assertEqual(frame["sequence"], x)
                self.assertEqual(frame["objects"]["inst:a"]["bbox"], [x, 0, x + 4, 2])

    def test_optimizer_sampling_covers_early_spreading_and_late_convergence(self):
        early_iterations = list(range(30, 241, 30))
        late_iterations = list(range(585, 3001, 345))
        with patch.dict(os.environ, {
            "ECC_REPLAY_SAMPLE_ITERATIONS": "30", "ECC_REPLAY_MAX_ITERATION_SAMPLES": "16",
        }):
            for end, expected in ((300, early_iterations), (3000, early_iterations + late_iterations)):
                with self.subTest(end=end), tempfile.TemporaryDirectory() as tmp:
                    recorder, params, db = self.make_placement(tmp)
                    for iteration in range(1, end + 1):
                        if recorder.due(iteration, total_iterations=3000):
                            recorder.sample(params, db, [iteration, 0], "pre_optimizer_step", iteration)
                    frames = [json.loads(p.read_text()) for p in sorted(Path(tmp).glob("dp-*.json"))]
                    iterations = [frame["iteration"] for frame in frames]
                    self.assertEqual(iterations, expected)
                    self.assertLessEqual(len(iterations), recorder.max_iteration_samples)

    def test_optimizer_iteration_restart_preserves_hard_cap(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "ECC_REPLAY_SAMPLE_ITERATIONS": "2", "ECC_REPLAY_MAX_ITERATION_SAMPLES": "7",
        }):
            recorder, params, db = self.make_placement(tmp)
            for window, end in enumerate((4, 100)):
                for iteration in range(1, end + 1):
                    if recorder.due(iteration):
                        recorder.sample(params, db, [iteration, window], "pre_optimizer_step", iteration)
            self.assertFalse(recorder.due(101))
            recorder.sample(params, db, [101, 0], "pre_optimizer_step", iteration=101)
            recorder.sample(params, db, [102, 0], "placement_end")
            frames = [json.loads(p.read_text()) for p in sorted(Path(tmp).glob("dp-*.json"))]
            self.assertEqual([f["iteration"] for f in frames[:-1]], [2, 4, 2, 6, 14, 30, 62])
            self.assertEqual(recorder.iteration_samples, recorder.max_iteration_samples)
            self.assertEqual(frames[-1]["phase"], "placement_end")

    def test_optimizer_skips_iteration_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder, params, db = self.make_placement(tmp)
            self.assertFalse(recorder.due(0, total_iterations=3000))
            recorder.sample(params, db, [0, 0], "pre_optimizer_step", iteration=0)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_duplicate_optimizer_snapshot_does_not_advance_spacing(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "ECC_REPLAY_SAMPLE_ITERATIONS": "30", "ECC_REPLAY_MAX_ITERATION_SAMPLES": "16",
        }):
            recorder, params, db = self.make_placement(tmp)
            recorder.sample(params, db, [1, 0], "pre_optimizer_step", iteration=30)
            self.assertTrue(recorder.due(60))
            recorder.sample(params, db, [1, 0], "pre_optimizer_step", iteration=60)
            self.assertTrue(recorder.due(61))
            recorder.sample(params, db, [2, 0], "pre_optimizer_step", iteration=61)
            self.assertFalse(recorder.due(90))
            self.assertTrue(recorder.due(91))
            self.assertEqual(recorder.iteration_samples, 2)

    def test_default_and_invalid_iteration_cap(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            os.environ.pop("ECC_REPLAY_MAX_ITERATION_SAMPLES", None)
            self.assertEqual(PlacementReplayCapture(tmp, 10).max_iteration_samples, 16)
            for invalid in ("0", "-1", "1.5"):
                with self.subTest(value=invalid), self.assertRaises(ValueError):
                    os.environ["ECC_REPLAY_MAX_ITERATION_SAMPLES"] = invalid
                    PlacementReplayCapture(tmp, 10)

    def test_only_consecutive_equal_snapshots_in_same_scope_are_suppressed(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder, params, db = self.make_placement(tmp)
            for x in (1.1, 1.2, 2, 1):
                recorder.sample(params, db, [x, 0], "placement")
            params.macro_only = True
            recorder.sample(params, db, [1, 0], "macro")
            db.pydb.node_size_x[0] = 5
            recorder.sample(params, db, [1, 0], "resized")
            frames = [json.loads(p.read_text()) for p in sorted(Path(tmp).glob("dp-*.json"))]
            self.assertEqual([f["objects"]["inst:a"]["bbox"][0] for f in frames], [1, 2, 1, 1, 1])
            self.assertEqual([f["scope"] for f in frames], ["instances"] * 3 + ["macros"] * 2)

    def test_native_payload_is_spliced_verbatim(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "ECC_REPLAY_CAPTURE_DIR": tmp, "ECC_REPLAY_START_NS": "10",
        }):
            payload = '{ "inst:a" : {"name":"brace }"} }'
            raw_db = SimpleNamespace(module=SimpleNamespace(replay_geometry=lambda: " " + payload + "\n"))
            capture_native_backend(raw_db, 'phase "a"')
            serialized = next(Path(tmp).glob("dp-native-*.json")).read_text()
            self.assertIn(payload, serialized)
            frame = json.loads(serialized)
            self.assertEqual(frame["phase"], 'phase "a"')
            self.assertEqual(frame["objects"], json.loads(payload))

    def test_multi_fence_replay_captures_final_abacus_geometry(self):
        from dreamplace.BasicPlace import BasicPlace

        def region_ops(region_id, params, placedb, data, device):
            def greedy(pos):
                return pos + [1, 0], pos, pos

            def abacus(pos, pos_ml, pos_gl):
                return pos + [0, region_id + 1]

            return greedy, abacus

        with tempfile.TemporaryDirectory() as tmp:
            recorder, params, db = self.make_placement(tmp)
            db.regions = ["fence"]
            placer = SimpleNamespace(build_fence_region_legalization=region_ops,
                                     op_collections=SimpleNamespace(legality_check_op=lambda pos: True))
            legalize, _ = BasicPlace.build_multi_fence_region_legalization(placer, params, db, None, "cpu")
            result = legalize(np.array([0, 0]))
            np.testing.assert_array_equal(result, [2, 3])
            recorder.sample(params, db, result, "after_legalization")
            recorder.sample(params, db, result, "placement_end")
            frame_path, = Path(tmp).glob("*.json")
            frame = json.loads(frame_path.read_text())
            self.assertEqual(frame["phase"], "fence_abacus")
            self.assertEqual(frame["objects"]["inst:a"]["bbox"], [2, 3, 6, 5])

    def test_native_frame_interrupts_placement_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "ECC_REPLAY_CAPTURE_DIR": tmp, "ECC_REPLAY_START_NS": "10",
        }):
            recorder, params, db = self.make_placement(tmp)
            recorder.sample(params, db, [0, 0], "placement")
            raw_db = SimpleNamespace(module=SimpleNamespace(replay_geometry=lambda: "{}"))
            capture_native_backend(raw_db, "native_commit")
            recorder.sample(params, db, [0, 0], "placement_end")
            self.assertTrue((Path(tmp) / "dp-000001.json").is_file())

    def test_native_capture_rejects_invalid_geometry(self):
        for payload in ("[]", "{", "}", "", '{"a":}', '{"a":[NaN]}', '{"a":Infinity}',
                        '{"a":-Infinity}', '{"a":1e999}'):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, {"ECC_REPLAY_CAPTURE_DIR": tmp, "ECC_REPLAY_START_NS": "10"},
            ):
                raw_db = SimpleNamespace(module=SimpleNamespace(replay_geometry=lambda: payload))
                with self.assertLogs(level="ERROR"):
                    capture_native_backend(raw_db, "native_commit")
                self.assertEqual(list(Path(tmp).iterdir()), [Path(tmp) / "error.json"])

    def test_failed_writes_stop_and_publish_error_atomically(self):
        replace_file = os.replace
        for kind in ("sample", "native"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                "ECC_REPLAY_CAPTURE_DIR": tmp, "ECC_REPLAY_START_NS": "10",
            }):
                marker = Path(tmp) / "error.json"
                old_error = '{"error":"previous failure"}'
                marker.write_text(old_error, encoding="utf-8")

                def fail_frame_replace(source, target):
                    self.assertEqual(source.parent, target.parent)
                    if target != marker:
                        raise OSError("cannot replace replay frame")
                    self.assertEqual(marker.read_text(encoding="utf-8"), old_error)
                    self.assertIn("capture failed", json.loads(source.read_text(encoding="utf-8"))["error"])
                    replace_file(source, target)

                recorder, params, db = self.make_placement(tmp)
                raw = SimpleNamespace(module=SimpleNamespace(
                    ecc=SimpleNamespace(replay_geometry=Mock(return_value="{}")),
                ))
                with (
                    patch("dreamplace.replay_capture.os.replace", side_effect=fail_frame_replace) as replace,
                    self.assertLogs(level="ERROR"),
                ):
                    for _ in range(2):
                        if kind == "sample":
                            recorder.sample(params, db, [0, 0], "placement")
                        else:
                            capture_native_backend(raw, "commit")
                self.assertEqual(replace.call_count, 2)
                sources = [call.args[0] for call in replace.call_args_list]
                self.assertEqual(len(set(sources)), 2)
                for call in replace.call_args_list:
                    source, target = call.args
                    self.assertNotEqual(source, target.with_suffix(".tmp"))
                self.assertEqual(list(Path(tmp).iterdir()), [marker])
                self.assertIn("capture failed", json.loads(marker.read_text(encoding="utf-8"))["error"])
                if kind == "native":
                    raw.module.ecc.replay_geometry.assert_called_once()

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

    def test_native_frames_sanitize_metrics_and_survive_identical_timestamps(self):
        metrics = {"count": np.int64(7), "score": np.float32(1.5), "accepted": np.bool_(True),
                   "label": "ok", "nan": float("nan"), "positive": np.float32(np.inf),
                   "negative": -np.inf, "array": np.array([2]), "rounds": [1, 2]}
        expected = {"count": 7, "score": 1.5, "accepted": True, "label": "ok"}
        stamp = 10**16
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"ECC_REPLAY_CAPTURE_DIR": tmp, "ECC_REPLAY_START_NS": "10"}
        ), patch("dreamplace.replay_capture.time.monotonic_ns", return_value=stamp), patch(
            "dreamplace.replay_capture._aux_sequence", iter(range(2))
        ):
            raw_db = SimpleNamespace(module=SimpleNamespace(replay_geometry=lambda: "{}"))
            for phase, summary in (("first", metrics), ("second", None)):
                capture_native_backend(raw_db, phase, summary)
            paths = sorted(Path(tmp).glob("dp-native-*.json"))
            self.assertEqual([path.name for path in paths], [f"dp-native-{stamp}-{i}.json" for i in range(2)])
            frames = [json.loads(path.read_text()) for path in paths]
            self.assertEqual([frame["sequence"] for frame in frames], [0, 1])
            self.assertEqual([frame["elapsed_ns"] for frame in frames], [stamp - 10] * 2)
            by_phase = {frame["phase"]: frame["metrics"] for frame in frames}
            self.assertEqual(by_phase, {"first": expected, "second": {}})
            self.assertIs(by_phase["first"]["accepted"], True)

    def test_placement_sample_sanitizes_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder, params, db = self.make_placement(tmp)
            recorder.sample(params, db, [0, 0], "initial_working_state", metrics={
                "count": np.int64(7), "score": np.float32(1.5), "accepted": np.bool_(True),
                "label": "ok", "nan": np.float64(np.nan), "positive": np.inf,
                "negative": np.float32(-np.inf), "array": np.array([2]),
            })
            frame_path, = Path(tmp).iterdir()
            frame = json.loads(frame_path.read_text(encoding="utf-8"))
            self.assertEqual(frame["metrics"], {
                "sampled_instances": 1, "count": 7, "score": 1.5, "accepted": True, "label": "ok",
            })
            self.assertIs(frame["metrics"]["accepted"], True)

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

    def test_apply_skips_openroad_committed_sample_after_sizing(self):
        from dreamplace.macroPlaceDB import MacroPlaceDB

        for mode in ("joint", "size_only", "place_only"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                recorder, params, db = self.make_placement(tmp)
                params.placement_sizing_mode = mode
                params.place_io_engine = "openroad"
                db.num_movable_nodes = 1
                db.node_x = np.zeros(1)
                db.node_y = np.zeros(1)
                db.write_sizing_back = Mock(return_value={"ok": True, "accepted_count": 1})
                db.write_placement_back = Mock()

                MacroPlaceDB.apply(db, params, [5], [15])

                x, y = db.write_placement_back.call_args.args
                np.testing.assert_array_equal(x, [5])
                np.testing.assert_array_equal(y, [15])
                self.assertEqual(db.write_placement_back.call_args.kwargs, {
                    "refresh_parasitics": mode != "size_only",
                })
                if mode == "place_only":
                    db.write_sizing_back.assert_not_called()
                    frame_path, = Path(tmp).iterdir()
                    frame = json.loads(frame_path.read_text(encoding="utf-8"))
                    self.assertEqual(frame["state_domain"], "native_committed")
                    self.assertEqual(frame["objects"]["inst:a"]["bbox"], [5, 15, 9, 17])
                else:
                    db.write_sizing_back.assert_called_once()
                    self.assertEqual(list(Path(tmp).iterdir()), [])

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
            self.assertEqual(capture.sequence, 1)
            capture.sample(params, db, np.array([6, 10, 15, 20]), 'writeback', committed=True)
            frames = [json.loads(p.read_text()) for p in sorted(Path(tmp).glob('*.json'))]
            expected = {
                'inst:a': {'kind': 'instance', 'name': 'a', 'bbox': [110, 230, 120, 250], 'placed': True},
                'inst:m': {'kind': 'macro', 'name': 'm', 'bbox': [120, 240, 160, 290], 'placed': True},
                'die': {'kind': 'die', 'name': 'placement region', 'bbox': [100, 200, 300, 400]},
            }
            self.assertEqual(frames[0]['objects'], expected)
            expected['inst:a']['bbox'] = [112, 230, 122, 250]
            self.assertEqual(frames[1]['objects'], expected)
            self.assertLessEqual(frames[0]['elapsed_ns'], frames[1]['elapsed_ns'])
            self.assertEqual(frames[1]['state_domain'], 'native_committed')

    def test_samples_restore_active_padding_and_halos_to_physical_origins(self):
        db = SimpleNamespace(
            num_physical_nodes=3, num_movable_nodes=2, node_names=[b"a", b"m", b"fixed"],
            node_is_hard_macro=[False, True, True], movable_macro_idx=np.array([1]),
            is_pin_lower_x=np.array([True]), is_pin_lower_y=np.array([False]),
            num_place_blockages=0, fixed_slice=slice(2, 3),
            pydb=SimpleNamespace(node_size_x=[10, 40, 50], node_size_y=[20, 50, 60]),
            xl=0, yl=0, xh=100, yh=100,
        )
        cases = (
            ("initial_working_state", 2, False, False, 4, 5, [8, 11, 30, 40, 44, 60]),
            ("pre_optimizer_step", 2, False, False, 4, 5, [8, 11, 30, 40, 44, 60]),
            ("after_legalization", 2, False, True, 0, 0, [8, 18, 30, 40, 50, 60]),
            ("initial_working_state", 2, True, False, 4, 5, [10, 13, 30, 40, 44, 60]),
            ("pre_optimizer_step", 2, True, False, 4, 5, [10, 13, 30, 40, 44, 60]),
            ("after_legalization", 2, True, True, 0, 0, [10, 20, 30, 40, 50, 60]),
            ("after_detailed_placement", 0, True, True, 0, 0, [10, 20, 30, 40, 50, 60]),
        )
        for phase, padding, single_sided, halo_restored, pin_x, pin_y, positions in cases:
            with self.subTest(phase=phase, single_sided=single_sided), tempfile.TemporaryDirectory() as tmp:
                recorder = PlacementReplayCapture(tmp, 0)
                params = SimpleNamespace(
                    scale_factor=0.5, shift_factor=[100, 200], cell_padding_x=padding,
                    single_side_cell_padding_flag=int(single_sided),
                    macro_halo_x=3, macro_halo_y=6, _replay_macro_halo_restored=halo_restored,
                    macro_pin_halo_x=pin_x, macro_pin_halo_y=pin_y,
                )
                pos = np.array(positions, dtype=np.float32)
                recorder.sample(params, db, pos, phase, iteration=30)
                frame = json.loads((Path(tmp) / "dp-000000.json").read_text())
                self.assertEqual({name: obj["bbox"] for name, obj in frame["objects"].items()}, {
                    "inst:a": [120, 280, 130, 300], "inst:m": [140, 300, 180, 350],
                    "inst:fixed": [160, 320, 210, 380], "die": [100, 200, 300, 400],
                })
                np.testing.assert_array_equal(pos, positions)

    def test_invalid_placement_geometry_writes_error_marker(self):
        cases = (
            ("db", "pydb", None, "missing placement PyDB"),
            ("db", "xh", np.nan, "invalid placement die bounds"),
            ("db", "yh", -1, "invalid placement die bounds"),
            ("db", "node_names", [], "incomplete placement instance data"),
            ("db", "num_terminal_NIs", 2, "invalid placement instance count"),
            ("pydb", "node_size_x", [], "incomplete placement instance data"),
            ("pydb", "node_size_x", [np.nan], "nonfinite replay geometry"),
            ("pydb", "node_size_y", [np.inf], "nonfinite replay geometry"),
            ("pydb", "node_size_y", [1e30], "invalid value encountered"),
            ("params", "shift_factor", [0], "invalid placement shift"),
            ("params", "shift_factor", [np.inf, 0], "invalid placement shift"),
        )
        for owner, member, value, message in cases:
            with self.subTest(member=member, value=value), tempfile.TemporaryDirectory() as tmp:
                recorder, params, db = self.make_placement(tmp)
                setattr({"db": db, "pydb": db.pydb, "params": params}[owner], member, value)
                with self.assertLogs(level="ERROR") as logs:
                    recorder.sample(params, db, [0, 0], "initial_working_state")
                self.assertIn(message, logs.output[0])
                marker, = Path(tmp).iterdir()
                self.assertEqual(marker.name, "error.json")
                self.assertEqual(json.loads(marker.read_text(encoding="utf-8")), {
                    "error": "placement capture failed",
                })

    def test_non_utf8_instance_name_is_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder, params, db = self.make_placement(tmp)
            db.node_names = [b"u\xff1"]
            recorder.sample(params, db, [0, 0], "initial_working_state")
            frame_path, = Path(tmp).iterdir()
            frame = json.loads(frame_path.read_text(encoding="utf-8"))
            self.assertEqual(frame["objects"]["inst:u\ufffd1"]["name"], "u\ufffd1")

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
