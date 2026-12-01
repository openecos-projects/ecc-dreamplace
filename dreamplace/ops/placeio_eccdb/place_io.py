import gzip
import importlib
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dreamplace.ops.placeio_common.backend_contract import ecc_backend_caps
from dreamplace.ops.placeio_eccdb.export_options import PyDbExportOptions
from .backend_caps import DEFAULT_BACKEND_CAPS


def write_def(database, filename):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".gz":
        database.write_def(str(path))
        return True
    with TemporaryDirectory(dir=path.parent) as scratch:
        plain = Path(scratch) / path.stem
        compressed = Path(scratch) / path.name
        database.write_def(str(plain))
        with plain.open("rb") as source, gzip.open(compressed, "wb") as target:
            shutil.copyfileobj(source, target)
        compressed.replace(path)
    return True


class _ZippedRows:
    """A reusable, lazy row view over fixed-length columns."""

    def __init__(self, *columns):
        self._columns = columns
        self._length = min(map(len, columns), default=0)

    def __len__(self):
        return self._length

    def __iter__(self):
        return zip(*self._columns)


class _ColumnDictRows(_ZippedRows):
    def __init__(self, columns):
        super().__init__(*columns.values())
        self._keys = tuple(columns)

    def __iter__(self):
        return (dict(zip(self._keys, values)) for values in super().__iter__())


class ColumnarPlaceTable:
    def __init__(self, geometry, timing, backend):
        self.geometry = geometry
        self.timing = timing
        self.backend = backend
        for kind in ("node", "pin", "net"):
            names = getattr(geometry, f"{kind}_names")
            setattr(self, f"{kind}_name2id_map", {name: i for i, name in enumerate(names)})

    def __getattr__(self, name):
        if self.timing is not None and hasattr(self.timing, name):
            return getattr(self.timing, name)
        return getattr(self.geometry, name)

    @staticmethod
    def _csr_rows(values, starts):
        rows = np.empty(max(0, len(starts) - 1), dtype=object)
        for i, (begin, end) in enumerate(zip(starts, starts[1:])):
            rows[i] = values[begin:end]
        return rows

    @property
    def node2pin_map(self):
        return self._csr_rows(self.flat_node2pin_map, self.flat_node2pin_start_map)

    @property
    def net2pin_map(self):
        return self._csr_rows(self.flat_net2pin_map, self.flat_net2pin_start_map)

    @property
    def regions(self):
        return list(self._csr_rows(self.flat_region_boxes, self.flat_region_boxes_start))

    @property
    def flat_libcell_info(self):
        return _ZippedRows(self.flat_libcell_names, *self.flat_libcell_info_indices.T)

    @property
    def flat_libarc_info(self):
        return _ZippedRows(
            self.flat_libarc_source_ports,
            self.flat_libarc_sink_ports,
            *self.flat_libarc_info_indices.T,
        )

    @property
    def flat_libcell_main_id2size_vt_limit(self):
        return _ZippedRows(
            self.flat_libcell_family_names, *self.flat_libcell_family_limits.T
        )

    @property
    def hold_launches(self):
        return _ColumnDictRows(self.hold_launch_columns)

    @property
    def hold_contexts(self):
        return _ColumnDictRows(self.hold_context_columns)

    def write_macro_placement_back(self, x, y):
        return self.backend.session.apply_placement(x, y, "macro")

    def apply_sizing(self, nodes, names):
        try:
            accepted = self.backend.session.apply_sizing(nodes, names)
        except (ValueError, RuntimeError) as error:
            return {"ok": False, "accepted_count": 0, "rejected_count": len(nodes), "message": str(error)}
        return {"ok": True, "accepted_count": accepted, "rejected_count": 0, "requires_refresh": bool(accepted)}

    def apply_buffer_actions(self, actions, action_digest):
        from dreamplace.ops.buffer_insertion.buffering_lane import _action_digest

        try:
            if _action_digest(actions) != action_digest:
                raise ValueError("buffer action digest mismatch")
            native = self.backend.buffer_actions(actions) if actions else []
            session = self.backend.session
            accepted = session.apply_buffer_actions(native, session.buffer_action_digest(native))
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            return {"ok": False, "status": "rejected", "accepted_count": 0, "failed_count": 0,
                    "rejected_count": len(actions), "topology_mutated": False, "message": str(error)}
        return {
            "ok": True,
            "status": "accepted" if accepted else "skipped",
            "accepted_count": accepted,
            "rejected_count": 0,
            "failed_count": 0,
            "topology_mutated": bool(accepted),
            "requires_refresh": bool(accepted),
            "committed_buffer_instance_names": [row["instance_name"] for row in native],
            "committed_downstream_net_names": [row["net_name"] for row in native],
            "moved_load_pin_names": list(dict.fromkeys(pin for row in native for pin in row["sink_pins"])),
        }


class EccdbPlaceIOBackend:
    """ECC timing/mutation protocol backed by a live EccDB Database."""

    def __init__(self, database, params):
        PlaceSession = importlib.import_module(type(database).__module__).PlaceSession

        self.database = database
        self.module = self.database
        timing = bool(getattr(params, "with_sta", False))
        hold = bool(getattr(params, "timing_hold_enabled", False))
        inputs = dict(getattr(params, "design_inputs", {}) or {})
        export = PyDbExportOptions.from_params(params)
        grid_x = int(getattr(params, "route_num_bins_x", 512) or 512)
        grid_y = int(getattr(params, "route_num_bins_y", 512) or 512)
        routability = bool(getattr(params, "routability_opt_flag", False))
        spef_path = str(inputs.get("spef_path") or inputs.get("spef") or "")
        hierarchy_verilog = str(inputs.get("hierarchy_verilog") or inputs.get("verilog") or "")
        lib = inputs.get("lib")
        if isinstance(lib, (str, Path)):
            lib = [lib]
        self.session = PlaceSession(database, {
            **asdict(export),
            "with_routability": routability,
            "grid_x": grid_x,
            "grid_y": grid_y,
            "threads": int(inputs.get("thread_number") or 1),
            "liberty_paths": [str(path) for path in lib] if lib is not None else [],
            "hierarchy_verilog": hierarchy_verilog,
            "sdc_path": str(inputs.get("sdc") or ""),
            "spef_path": spef_path,
            "work_dir": str(inputs.get("work_dir") or ""),
            "timing_model_only": getattr(params, "timing_rc_mode", "placement") == "gr"
            or bool(inputs.get("timing_model_only")),
        })
        self.pydb = None
        self.timing_enabled = timing
        self.hold_enabled = hold
        self.backend_caps = ecc_backend_caps(timing=timing, backend="eccdb")
        self.refresh_generation = 0
        self.sparse_timing_view = None
        self.read_tables("full_rebuild")

    def read_tables(self, mode):
        geometry = self.session.physical_table(fresh=self.pydb is not None)
        timing = self.session.refresh_timing(mode) if self.timing_enabled else None
        if timing is not None:
            for name, value in vars(timing).items():
                if name in ("timing_sparse", "timing_min_sparse"):
                    value["metadata"] = json.loads(value.pop("metadata_json"))
                elif name.endswith("_valid") or name in (
                    "flat_libarc_is_latch_data",
                    "main_id_is_sizeable",
                ):
                    column = np.asarray(value)
                    if column.dtype != np.bool_ and np.any((column != 0) & (column != 1)):
                        raise RuntimeError(f"ECC timing column {name} must contain only 0 or 1")
                    setattr(timing, name, column.astype(np.bool_, copy=False))
        table = ColumnarPlaceTable(geometry, timing, self)
        if timing is not None:
            from dreamplace.ops.placeio_eccdb.timing_schema import validate_timing_schema

            self.sparse_timing_view = validate_timing_schema(table)
            if self.hold_enabled:
                from dreamplace.ops.placeio_eccdb.hold_schema import read_hold_timing_schema

                read_hold_timing_schema(table)
            self.backend_caps = replace(
                ecc_backend_caps(
                    timing=True, parasitics_initialization=timing.timing_parasitics_initialization,
                    backend="eccdb",
                ),
                supports_apply_sizing=True,
                supports_buffer_commit=True,
                supports_committed_refresh=True,
            )
        self.pydb = table
        return table

    def def_save(self, filename):
        return write_def(self.database, filename)

    def verilog_save(self, filename):
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        self.database.write_verilog(str(filename))
        return True

    def tcl_save(self, filename):
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        self.database.write_macro_tcl(str(filename))
        return True

    def buffer_actions(self, actions):
        ordered_actions = sorted(
            enumerate(actions), key=lambda pair: pair[1].get("segment_tree_depth", -1)
        )
        if not ordered_actions:
            return []

        requested_masters = {
            action.get("buffer_master_name") for _, action in ordered_actions
        }
        libcell_index = {}
        for cell_index, name in enumerate(self.pydb.flat_libcell_names):
            if name in requested_masters:
                libcell_index.setdefault(name, cell_index)

        ports_by_index = {}
        for cell_index in libcell_index.values():
            port_start = int(self.pydb.cell_id_2_libpin_id_start[cell_index])
            port_end = int(self.pydb.cell_id_2_libpin_id_start[cell_index + 1])
            ports_by_index[cell_index] = set(
                self.pydb.flat_lib_pin_names[port_start:port_end]
            )

        arcs_by_index = {cell_index: set() for cell_index in ports_by_index}
        if arcs_by_index:
            for input_pin, output_pin, cell_index, *_ in self.pydb.flat_libarc_info:
                ports = ports_by_index.get(cell_index)
                if ports and input_pin in ports and output_pin in ports:
                    arcs_by_index[cell_index].add((input_pin, output_pin))

        rows = []
        occupied = set(self.pydb.node_names) | set(self.pydb.net_names)
        ancestry = {}
        next_name = 0
        for index, action in ordered_actions:
            if action["action_kind"] != "buffer_insert":
                raise ValueError("unsupported placement buffer action")
            sink_pins = list(action.get("downstream_pin_names") or [action["load_pin_name"]])
            net = action["net_name"]
            master = action["buffer_master_name"]
            cell_index = libcell_index.get(master)
            if cell_index is None:
                raise ValueError(f"{master!r} is not in list")
            arcs = arcs_by_index[cell_index]
            if len(arcs) != 1:
                raise ValueError(f"buffer master {master!r} has no unique input/output arc")
            input_pin, output_pin = next(iter(arcs))
            while f"eccdb_buffer_{next_name}" in occupied or f"eccdb_buffer_net_{next_name}" in occupied:
                next_name += 1
            name, downstream = f"eccdb_buffer_{next_name}", f"eccdb_buffer_net_{next_name}"
            next_name += 1
            depth = action.get("segment_tree_depth", -1)
            sinks = frozenset(sink_pins)
            chain = ancestry.setdefault(net, [])
            parent = next((key for level, branch, key in reversed(chain)
                           if level < depth and sinks <= branch), "")
            chain.append((depth, sinks, str(index)))
            rows.append({
                "action_id": str(index), "parent_action_id": parent,
                "source_net": net, "instance_name": name, "net_name": downstream, "master": master,
                "input_pin": input_pin, "output_pin": output_pin, "sink_pins": sink_pins,
                "x": round(action["candidate_location_x_dbu"]), "y": round(action["candidate_location_y_dbu"]),
            })
        return rows


class PlaceIOFunction:
    @staticmethod
    def _promote(raw_db, **changes):
        raw_db.backend_caps = replace(raw_db.backend_caps, **changes)

    @staticmethod
    def pydb(raw_db):
        return raw_db.pydb

    @staticmethod
    def backend_caps(raw_db=None):
        if isinstance(raw_db, EccdbPlaceIOBackend):
            return raw_db.backend_caps.to_dict()
        return DEFAULT_BACKEND_CAPS.to_dict()

    @staticmethod
    def write_def(raw_db, filename):
        return raw_db.def_save(filename)

    @staticmethod
    def write_tcl(raw_db, filename):
        return raw_db.tcl_save(filename)

    @staticmethod
    def write_verilog(raw_db, filename):
        return raw_db.verilog_save(filename)

    @staticmethod
    def apply_sizing(raw_db, cell_ids, cell_master_names, *, current_cell_ids=None):
        if not raw_db.timing_enabled:
            raise RuntimeError("ECC backend does not support sizing writeback")
        pydb = raw_db.pydb
        if len(cell_ids) != len(pydb.inst_main_id):
            raise ValueError("sizing target count does not match ECC PyPlaceDB nodes")
        if current_cell_ids is not None and len(current_cell_ids) != len(cell_ids):
            raise ValueError("sizing source count does not match target nodes")
        node_ids = []
        target_names = []
        for node_id, target_id in enumerate(cell_ids):
            target_id = int(target_id)
            main_id = int(pydb.inst_main_id[node_id])
            if main_id < 0:
                if target_id >= 0:
                    raise ValueError(f"node {node_id} has no Liberty family")
                continue
            start = int(pydb.main_id_2_cell_id_start[main_id])
            end = int(pydb.main_id_2_cell_id_start[main_id + 1])
            current_id = (
                start + int(pydb.inst_libcell_offset[node_id])
                if current_cell_ids is None else int(current_cell_ids[node_id])
            )
            if target_id == current_id:
                continue
            if not start <= target_id < end or target_id >= len(cell_master_names):
                raise ValueError(f"node {node_id} sizing target is outside its Liberty family")
            node_ids.append(node_id)
            target_names.append(cell_master_names[target_id])
        if not node_ids:
            return {"ok": True, "accepted_count": 0, "requested_count": 0, "rejected_count": 0}
        try:
            summary = dict(pydb.apply_sizing(node_ids, target_names) or {})
        except AttributeError as exc:
            raise RuntimeError("ECC native PyPlaceDB has no sizing transaction") from exc
        summary["requested_count"] = len(node_ids)
        if (
            bool(summary.get("ok"))
            and int(summary.get("accepted_count", 0) or 0) == len(node_ids)
        ):
            PlaceIOFunction._promote(raw_db, supports_apply_sizing=True)
            from dreamplace.replay_capture import capture_native_backend

            capture_native_backend(raw_db, "sizing_committed", summary)
        return summary

    @staticmethod
    def apply_buffer_actions(raw_db, actions, action_digest):
        if not raw_db.timing_enabled:
            raise RuntimeError("ECC backend does not support buffer commit")
        try:
            summary = dict(raw_db.pydb.apply_buffer_actions(list(actions), action_digest))
        except AttributeError as exc:
            raise RuntimeError("ECC native PyPlaceDB has no buffer transaction") from exc
        for kind in ("accepted", "rejected", "failed"):
            summary[f"{kind}_action_count"] = int(summary[f"{kind}_count"])
        if (
            str(summary.get("status") or "") in {"accepted", "ok"}
            and int(summary.get("accepted_count", 0) or 0) > 0
        ):
            PlaceIOFunction._promote(raw_db, supports_buffer_commit=True)
        return summary


    @staticmethod
    def read(params, data_manager):
        database = getattr(data_manager, "eccdb_database", data_manager)
        return EccdbPlaceIOBackend(database, params)

    @staticmethod
    def apply(raw_db, x, y):
        return raw_db.session.apply_placement(x, y)

    @staticmethod
    def refresh(raw_db, *, refresh_mode="full_rebuild", rebuild_mode="full_rebuild"):
        from dreamplace.replay_capture import capture_native_backend

        from .refresh import refresh

        result = refresh(raw_db, refresh_mode, rebuild_mode)
        capture_native_backend(raw_db, "topology_refresh_complete")
        return result
