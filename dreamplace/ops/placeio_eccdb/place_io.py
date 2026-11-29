import gzip
import importlib
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dreamplace.ops.placeio_common.backend_contract import ecc_backend_caps
from dreamplace.ops.placeio_ecc.export_options import PyDbExportOptions
from dreamplace.ops.placeio_ecc.place_io import ECCPlaceIOBackend, PlaceIOFunction as LegacyPlaceIO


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
        rows = np.empty(len(starts) - 1, dtype=object)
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
        return zip(self.flat_libcell_names, *self.flat_libcell_info_indices.T.tolist())

    @property
    def flat_libarc_info(self):
        return zip(self.flat_libarc_source_ports, self.flat_libarc_sink_ports, *self.flat_libarc_info_indices.T)

    @property
    def flat_libcell_main_id2size_vt_limit(self):
        return zip(self.flat_libcell_family_names, *self.flat_libcell_family_limits.T.tolist())

    @property
    def hold_launches(self):
        return self._column_rows(self.hold_launch_columns)

    @property
    def hold_contexts(self):
        return self._column_rows(self.hold_context_columns)

    @staticmethod
    def _column_rows(columns):
        return (dict(zip(columns, values)) for values in zip(*columns.values()))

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


class EccdbPlaceIOBackend(ECCPlaceIOBackend):
    """ECC timing/mutation protocol backed by a live EccDB Database."""

    def __init__(self, database, params, workspace):
        PlaceSession = importlib.import_module(type(database).__module__).PlaceSession

        self.database = database
        timing = bool(getattr(params, "with_sta", False))
        hold = bool(getattr(params, "timing_hold_enabled", False))
        inputs = dict(getattr(params, "design_inputs", {}) or {})
        export = PyDbExportOptions.from_params(params)
        grid_x = int(getattr(params, "route_num_bins_x", 512) or 512)
        grid_y = int(getattr(params, "route_num_bins_y", 512) or 512)
        routability = bool(getattr(params, "routability_opt_flag", False))
        spef_path = str(inputs.get("spef_path") or inputs.get("spef") or "")
        self.session = PlaceSession(database, {
            **asdict(export),
            "with_routability": routability,
            "grid_x": grid_x,
            "grid_y": grid_y,
            "threads": int(inputs.get("thread_number") or 1),
            "liberty_paths": [str(path) for path in inputs.get("lib", ())],
            "sdc_path": str(inputs.get("sdc") or ""),
            "spef_path": spef_path,
            "work_dir": str(inputs.get("work_dir") or ""),
            "timing_model_only": getattr(params, "timing_rc_mode", "placement") == "gr"
            or bool(inputs.get("timing_model_only")),
        })
        super().__init__(
            module=self, workspace=workspace, dm_inst=None, pydb=None,
            backend_caps=ecc_backend_caps(timing=timing),
            timing_enabled=timing, hold_enabled=hold, timing_inputs=inputs,
            route_num_bins_x=grid_x, route_num_bins_y=grid_y,
            with_routability=routability, export_options=export,
        )
        self.read_tables("full_rebuild")

    def read_tables(self, mode):
        geometry = self.session.physical_table(fresh=self.pydb is not None)
        timing = self.session.refresh_timing(mode) if self.timing_enabled else None
        if timing is not None:
            for name, value in vars(timing).items():
                if name in ("timing_sparse", "timing_min_sparse"):
                    value["metadata"] = json.loads(value.pop("metadata_json"))
                elif name.endswith("_valid"):
                    setattr(timing, name, np.asarray(value, dtype=np.bool_))
        table = ColumnarPlaceTable(geometry, timing, self)
        if timing is not None:
            from dreamplace.ops.placeio_ecc.timing_schema import validate_timing_schema

            self.sparse_timing_view = validate_timing_schema(table)
            if self.hold_enabled:
                from dreamplace.ops.placeio_ecc.hold_schema import read_hold_timing_schema

                read_hold_timing_schema(table)
            self.backend_caps = replace(
                ecc_backend_caps(timing=True, parasitics_initialization=timing.timing_parasitics_initialization),
                coordinate_source="eccdb",
                supports_apply_sizing=True,
                supports_buffer_commit=True,
                supports_committed_refresh=True,
            )
        else:
            self.backend_caps = replace(self.backend_caps, coordinate_source="eccdb")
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
        rows = []
        occupied = set(self.pydb.node_names) | set(self.pydb.net_names)
        ancestry = {}
        next_name = 0
        for index, action in sorted(enumerate(actions), key=lambda pair: pair[1].get("segment_tree_depth", -1)):
            if action["action_kind"] != "buffer_insert":
                raise ValueError("unsupported placement buffer action")
            sink_pins = list(action.get("downstream_pin_names") or [action["load_pin_name"]])
            net = action["net_name"]
            master = action["buffer_master_name"]
            start = int(self.pydb.flat_libcell_names.index(master))
            port_start = int(self.pydb.cell_id_2_libpin_id_start[start])
            port_end = int(self.pydb.cell_id_2_libpin_id_start[start + 1])
            ports = set(self.pydb.flat_lib_pin_names[port_start:port_end])
            arcs = [(a, b) for a, b, i, *_ in self.pydb.flat_libarc_info if i == start and a in ports and b in ports]
            if len(set(arcs)) != 1:
                raise ValueError(f"buffer master {master!r} has no unique input/output arc")
            input_pin, output_pin = arcs[0]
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


class PlaceIOFunction(LegacyPlaceIO):
    @staticmethod
    def read(params, data_manager):
        database = getattr(data_manager, "eccdb_database", data_manager)
        return EccdbPlaceIOBackend(database, params, str(getattr(data_manager, "dir_workspace", "")))

    @staticmethod
    def apply(raw_db, x, y):
        return raw_db.session.apply_placement(x, y)

    @staticmethod
    def refresh(raw_db, *, refresh_mode="full_rebuild", rebuild_mode="full_rebuild"):
        from .refresh import refresh

        return refresh(raw_db, refresh_mode, rebuild_mode)
