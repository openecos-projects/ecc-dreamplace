import gzip
import importlib
import json
import math
import operator
import re
import shutil
from copy import copy
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from itertools import chain, compress
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dreamplace.ops.placeio_common.backend_contract import ecc_backend_caps
from dreamplace.ops.placeio_eccdb.export_options import PyDbExportOptions, parse_flag, resolve_flag

from .backend_caps import DEFAULT_BACKEND_CAPS
from .setup_reference import SetupReference

_SIZING_CHUNK_SIZE = 65536
_BUS_INDICES = re.compile(r"(?:\[-?[0-9]+\])+$")


def _validate_ndarray_1d(values, name):
    if np.ma.isMaskedArray(values) and np.ma.is_masked(values):
        raise ValueError(f"{name} must not contain masked values")
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(f"{name} must be 1D")


def _as_int64_1d(values, name):
    _validate_ndarray_1d(values, name)
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be 1D")
    kind = raw.dtype.kind
    non_real = f"{name} must contain real numeric values"
    if kind not in "iufbSUTO":
        raise TypeError(non_real)

    int64 = np.iinfo(np.int64)
    out_of_range = f"{name} contains out-of-range int64 values"
    if kind in "SUTO" or (kind == "f" and not isinstance(values, np.ndarray)):
        converted = []
        # NumPy can promote mixed inputs to strings or round large integers to floats.
        for value in values:
            if isinstance(value, complex) or (
                isinstance(value, (np.generic, np.ndarray))
                and (value.ndim != 0 or value.dtype.kind not in "iufbSUT")
            ):
                raise TypeError(non_real)
            if isinstance(value, np.ndarray):
                value = value[()]
            if value is np.ma.masked:
                raise ValueError(f"{name} must not contain masked values")
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                raise ValueError(f"{name} must contain finite values")
            integer = int(value)
            if not int64.min <= integer <= int64.max:
                raise ValueError(out_of_range)
            converted.append(integer)
        return np.array(converted, dtype=np.int64)
    if kind == "u":
        if raw.size and int(raw.max()) > int64.max:
            raise ValueError(out_of_range)
    elif kind == "f":
        # The upper bound is exclusive because INT64_MAX rounds up in float64.
        float_limit = np.float64(-int64.min)
        if not np.isfinite(raw).all():
            raise ValueError(f"{name} must contain finite values")
        if ((raw < -float_limit) | (raw >= float_limit)).any():
            raise ValueError(out_of_range)
    return raw.astype(np.int64, copy=False)


def write_def(database, filename):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() != ".gz":
        database.write_def(str(path))
        return True
    with TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        if getattr(
            importlib.import_module(type(database).__module__), "NATIVE_DEF_GZIP", False
        ):
            database.write_def(str(staged))
        else:
            plain = Path(scratch) / path.stem
            database.write_def(str(plain))
            with plain.open("rb") as source, gzip.open(staged, "wb") as target:
                shutil.copyfileobj(source, target)
        staged.replace(path)
    return True


class _ZippedRows:
    """A reusable, lazy row view over fixed-length columns."""

    def __init__(self, *columns):
        self._columns = columns
        self._length = min(map(len, columns), default=0)

    def __len__(self):
        return self._length

    def __iter__(self):
        return zip(*self._columns, strict=False)

    def _slice_columns(self, index):
        for column in self._columns:
            if len(column) > self._length:
                column = column[:self._length]
            yield column[index]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return _ZippedRows(*self._slice_columns(index))
        index = range(self._length)[operator.index(index)]
        return tuple(column[index] for column in self._columns)


class _ColumnDictRows(_ZippedRows):
    def __init__(self, columns):
        super().__init__(*columns.values())
        self._keys = tuple(columns)

    def __iter__(self):
        return (dict(zip(self._keys, values, strict=False)) for values in super().__iter__())

    def __getitem__(self, index):
        if isinstance(index, slice):
            return _ColumnDictRows(dict(zip(self._keys, self._slice_columns(index), strict=False)))
        return dict(zip(self._keys, super().__getitem__(index), strict=False))


class TopologyRows:
    """Derive lazy name and connectivity indexes from the current carrier."""

    @staticmethod
    def _csr_rows(values, starts):
        rows = np.empty(max(0, len(starts) - 1), dtype=object)
        for i, (begin, end) in enumerate(zip(starts, starts[1:], strict=False)):
            rows[i] = values[begin:end]
        return rows

    @cached_property
    def node_name2id_map(self):
        return {name: i for i, name in enumerate(self.node_names)}

    @cached_property
    def pin_name2id_map(self):
        return {name: i for i, name in enumerate(self.pin_names)}

    @cached_property
    def net_name2id_map(self):
        return {name: i for i, name in enumerate(self.net_names)}

    @cached_property
    def node2pin_map(self):
        rows = self._csr_rows(self.flat_node2pin_map, self.flat_node2pin_start_map)
        rows.setflags(write=False)
        return rows

    @cached_property
    def net2pin_map(self):
        rows = self._csr_rows(self.flat_net2pin_map, self.flat_net2pin_start_map)
        rows.setflags(write=False)
        return rows


def _native_revision(backend):
    revision = getattr(getattr(backend, "database", None), "revision", None)
    return revision() if callable(revision) else revision


class ColumnarPlaceTable(TopologyRows):
    def __init__(self, geometry, timing, backend):
        self.geometry = geometry
        self.timing = timing
        self.backend = backend

    def __getattr__(self, name):
        if self.timing is not None and hasattr(self.timing, name):
            return getattr(self.timing, name)
        return getattr(self.geometry, name)

    @property
    def buffer_master_pins(self):
        """Older native tables expose only timing arcs, without pin eligibility."""
        pins = getattr(self.timing, "buffer_master_pins", None)
        return pins if pins is not None else getattr(self.geometry, "buffer_master_pins", None)

    @property
    def native_state_dirty(self):
        return bool(getattr(self.backend, "_timing_carrier_dirty", False))

    @cached_property
    def _clock_drivers(self):
        from .repair import physical_clock_drivers

        return physical_clock_drivers(self)

    @cached_property
    def rebuffer_clock_boundaries(self):
        """Do not traverse a clock-driving buffer as a data repeater."""
        _, outputs = self._clock_drivers
        nodes = self.pin2node_map[outputs]
        starts = self.flat_node2pin_start_map
        return nodes[starts[nodes + 1] - starts[nodes] == 2]

    def repair_design_inputs(self, design, timing, *, repair_net_tree):
        from .repair import repair_inputs

        return repair_inputs(self, design, timing, repair_net_tree)

    def refresh_positions(self, geometry):
        """Keep pin IDs valid for the current timing view until its next refresh."""
        old = self.geometry
        mismatch = "placement topology changed during position refresh"
        if old.node_names != geometry.node_names or old.net_names != geometry.net_names:
            raise RuntimeError(mismatch)
        if old.pin_names == geometry.pin_names:
            if not np.array_equal(old.pin2node_map, geometry.pin2node_map) or not np.array_equal(
                old.pin2net_map, geometry.pin2net_map
            ):
                raise RuntimeError(mismatch)
            self.geometry = geometry
            # Stable pin IDs do not guarantee the same ordering within CSR rows.
            for key in ("node2pin_map", "net2pin_map", "regions", "_clock_drivers",
                        "rebuffer_clock_boundaries"):
                self.__dict__.pop(key, None)
            return

        # A compatible cell resize can reinsert its pins into the same nets.
        # Only the pin-indexed geometry changes in this timing generation.
        by_name = {name: i for i, name in enumerate(geometry.pin_names)}
        if (
            len(by_name) != len(geometry.pin_names)
            or len(by_name) != len(old.pin_names)
            or len(self.pin_name2id_map) != len(old.pin_names)
        ):
            raise RuntimeError(mismatch)
        try:
            order = np.fromiter(map(by_name.__getitem__, old.pin_names), dtype=np.intp)
        except KeyError as exc:
            raise RuntimeError(mismatch) from exc
        if not np.array_equal(old.pin2node_map, geometry.pin2node_map[order]) or not np.array_equal(
            old.pin2net_map, geometry.pin2net_map[order]
        ):
            raise RuntimeError(mismatch)

        updated = copy(old)
        updated.node_x, updated.node_y = geometry.node_x, geometry.node_y
        updated.node_size_x, updated.node_size_y = geometry.node_size_x, geometry.node_size_y
        updated.node_orient = geometry.node_orient
        if hasattr(geometry, "node_master_names"):
            updated.node_master_names = geometry.node_master_names
        # pin_direct records the physical orientation, not input/output direction.
        updated.pin_direct = [geometry.pin_direct[i] for i in order]
        updated.pin_offset_x = geometry.pin_offset_x[order]
        updated.pin_offset_y = geometry.pin_offset_y[order]
        updated.pin_offset_x.setflags(write=False)
        updated.pin_offset_y.setflags(write=False)
        self.geometry = updated

    def writable_pin_maps(self):
        """Return writable node2pin and net2pin rows backed by private CSR copies."""
        return (
            self._csr_rows(self.flat_node2pin_map.copy(), self.flat_node2pin_start_map),
            self._csr_rows(self.flat_net2pin_map.copy(), self.flat_net2pin_start_map),
        )

    @cached_property
    def regions(self):
        return tuple(self._csr_rows(self.flat_region_boxes, self.flat_region_boxes_start))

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
        return _SessionWrites(self.backend).apply_sizing(nodes, names)

    def apply_buffer_actions(self, actions, action_digest):
        return _SessionWrites(self.backend).apply_buffer_actions(actions, action_digest)


class _SessionWrites:
    """Share native write accounting even when refresh discarded the table."""

    def __init__(self, backend):
        self.backend = backend

    def _native_write_error(self, revision_before, count, error):
        revision_after = _native_revision(self.backend) if revision_before is not None else None
        mutated = revision_after is not None and revision_after != revision_before
        if mutated:
            self.backend._timing_carrier_dirty = True
        return {
            "ok": False,
            "status": "failed" if mutated else "rejected",
            "accepted_count": 0,
            "failed_count": count if mutated else 0,
            "rejected_count": 0 if mutated else count,
            "topology_mutated": mutated,
            "requires_refresh": mutated,
            "message": str(error),
        }

    def apply_sizing(self, nodes, names):
        revision_before = _native_revision(self.backend)
        try:
            accepted = self.backend.session.apply_sizing(nodes, names)
        except (ValueError, RuntimeError) as error:
            return self._native_write_error(revision_before, len(nodes), error)
        if accepted > 0:
            self.backend._timing_carrier_dirty = True
        return {
            "ok": True,
            "accepted_count": accepted,
            "rejected_count": 0,
            "requires_refresh": bool(accepted),
        }

    def apply_buffer_actions(self, actions, action_digest):
        from dreamplace.ops.buffer_insertion.buffering_lane import _action_digest
        from dreamplace.ops.physical_action.buffer_action import parse_nonnegative_int

        revision_before = None
        try:
            if _action_digest(actions) != action_digest:
                raise ValueError("buffer action digest mismatch")
            kinds = {action["action_kind"] for action in actions}
            native, instance_names = [], []
            accepted = removed = 0
            if kinds == {"buffer_remove"}:
                instance_names = [action["instance_name"] for action in actions]
                if not all(isinstance(name, str) and name.strip() for name in instance_names):
                    raise ValueError("buffer_remove requires a nonblank string instance_name")
                revision_before = _native_revision(self.backend)
                removed = self.backend.session.remove_buffer_actions(instance_names)
            elif kinds == {"buffer_insert"}:
                native = self.backend.buffer_actions(actions)
                session = self.backend.session
                digest = session.buffer_action_digest(native)
                revision_before = _native_revision(self.backend)
                accepted = session.apply_buffer_actions(native, digest)
            elif kinds:
                raise ValueError("mixed or unsupported placement buffer actions")
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            summary = self._native_write_error(revision_before, len(actions), error)
            return {**summary, "native_db_mutated": summary["topology_mutated"], "removed_count": 0}
        removed_int = parse_nonnegative_int(removed)
        mutated = bool(accepted or removed)
        if mutated:
            self.backend._timing_carrier_dirty = True
        summary = {
            "ok": True,
            "status": "accepted" if mutated else "skipped",
            "accepted_count": accepted,
            "removed_count": removed,
            "rejected_count": 0,
            "failed_count": 0,
            "native_db_mutated": mutated,
            "topology_mutated": mutated,
            "requires_refresh": mutated,
            "removed_buffer_instance_names": (
                instance_names if removed_int is not None and removed_int > 0 else []
            ),
            "committed_buffer_instance_names": [],
        }
        if not (native and accepted):
            return summary
        return {
            **summary,
            "committed_buffer_instance_names": [row["instance_name"] for row in native],
            "committed_downstream_net_names": [row["net_name"] for row in native],
            "moved_load_pin_names": list(
                dict.fromkeys(pin for row in native for pin in row["sink_pins"])
            ),
        }


def _segment_index(action, key):
    value = action.get(key)
    return -1 if value is None else operator.index(value)


def _buffer_commit_order(indexed_action):
    # Node IDs follow insertion order. Keep the original request index
    # as the action ID, even when a parent follows a child in the request.
    _, action = indexed_action
    if action["action_kind"] != "buffer_insert":
        raise ValueError("unsupported placement buffer action")
    ratio = action.get("segment_split_ratio")
    if ratio is None:
        ratio = 0.0
    if isinstance(ratio, bool) or not isinstance(ratio, Real) or not math.isfinite(ratio):
        raise ValueError("buffer segment split ratio must be finite")
    return (
        action["net_name"],
        _segment_index(action, "segment_tree_depth"),
        _segment_index(action, "segment_parent_node_id"),
        _segment_index(action, "segment_child_node_id"),
        ratio,
    )


def _occupied_buffer_names(names):
    # Only these two families can collide. Keep the table cache small even
    # for large designs, and avoid shadowing a Verilog vector with a scalar.
    for name in names:
        if isinstance(name, (bytes, bytearray)):
            if not name.startswith(b"buffer_coord") and b"__buffer" not in name:
                continue
            name = name.decode("utf-8", errors="replace")
        if isinstance(name, str) and (name.startswith("buffer_coord") or "__buffer" in name):
            yield name
            bit = _BUS_INDICES.search(name)
            if bit:
                yield name[:bit.start()]


def _unique_buffer_name(base, occupied, counters, netlist):
    # Sizer uses physical names when resolving ties. Match the original
    # bare name followed by 0, 1, ... independently for each source net.
    index = counters.get(base, -1)
    while True:
        candidate = base if index == -1 else f"{base}{index}"
        index += 1
        # The placement projection omits supply and pinless nets.
        if (
            candidate not in occupied
            and netlist.find_net_id(candidate) is None
            and netlist.find_instance_id(candidate) is None
        ):
            counters[base] = index
            return candidate


@dataclass
class _BufferActionCache:
    occupied: frozenset[str]
    libcell_index: dict[str, int]
    arcs: dict[str, tuple[str, str] | None] = field(default_factory=dict)


class EccdbPlaceIOBackend:
    """ECC timing/mutation protocol backed by a live EccDB Database."""

    def __init__(self, database, params):
        PlaceSession = importlib.import_module(type(database).__module__).PlaceSession

        self.database = database
        timing = resolve_flag(params, "with_sta")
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
        self.repair_library_source = None
        if timing and lib:
            from dreamplace.ops.placeio_ecc.library_metadata import RepairLibrarySource

            lefs = inputs.get("lef_paths") or inputs.get("lef") or getattr(params, "lef_input", ())
            self.repair_library_source = RepairLibrarySource(lib, lefs)
        # Rebuffering rebuilds the timing graph in exported pin order. Native
        # detailed placement instead visits each cell in master terminal order.
        rebuild_timing_graph = timing and (
            resolve_flag(params, "repair_buffering_enable")
            or resolve_flag(params, "repair_buffering_midplace_enable")
        )
        # Explicit full STA and extracted/hold analyses own their current checks.
        # For pre-CTS repair also verify the resolved clock mode on every export.
        model_only = inputs.get("timing_model_only")
        if model_only is not None:
            model_only = parse_flag("timing_model_only", model_only)
        self._remap_setup = (
            rebuild_timing_graph
            and not spef_path
            and not hold
            and inputs.get("timing_mode") in (None, "model_only")
            and model_only is not False
        )
        self._setup_reference = None
        self.session = PlaceSession(database, {
            **asdict(export),
            "with_routability": routability,
            "rebuild_timing_carrier": rebuild_timing_graph,
            # A subsequent GR pass consumes DEF endpoint order, even when
            # the current sizing pass preserves native node-to-pin ordering.
            "publish_pin_order": (
                timing
                and not hold
                and not spef_path
                and (rebuild_timing_graph or getattr(params, "timing_rc_mode", None) == "gr")
            ),
            "ideal_clock_model_only": self._remap_setup,
            "grid_x": grid_x,
            "grid_y": grid_y,
            "threads": int(inputs.get("thread_number") or 1),
            "signal_rc_layer": str(getattr(params, "gpugr_bottom_routing_layer", "") or ""),
            "liberty_paths": [str(path) for path in lib] if lib is not None else [],
            "hierarchy_verilog": hierarchy_verilog,
            "sdc_path": str(inputs.get("sdc") or ""),
            "spef_path": spef_path,
            "work_dir": str(inputs.get("work_dir") or ""),
            "timing_model_only": getattr(params, "timing_rc_mode", "placement") == "gr"
            or model_only is True,
        })
        self.pydb = None
        self.timing_enabled = timing
        self.hold_enabled = hold
        self.backend_caps = ecc_backend_caps(timing=timing, backend="eccdb")
        self.refresh_generation = 0
        self._timing_carrier_dirty = False
        self._carrier_positions_synced = True
        self.sparse_timing_view = None
        self.read_tables("full_rebuild")

    def create_fast_egr_session(self, config):
        sdk = importlib.import_module(type(self.database).__module__)
        return sdk.FastEgrSession(self.database, config_dict=config)

    def revert_sizing(self, nodes, original_masters):
        return _SessionWrites(self).apply_sizing(nodes, original_masters)

    def remove_committed_buffers(self, actions, digest):
        if any(action.get("action_kind") != "buffer_remove" for action in actions):
            raise ValueError("rollback requires buffer removals")
        return _SessionWrites(self).apply_buffer_actions(actions, digest)

    def read_tables(self, mode):
        fresh = bool(
            self.pydb is not None
            or getattr(self, "_timing_carrier_dirty", False)
            or getattr(self, "refresh_generation", 0) > 0
        )
        geometry = self.session.physical_table(fresh=fresh)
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

            table.repair_library_source = self.repair_library_source
            remap = (
                self._remap_setup
                and timing.timing_preparation_mode == "model_only"
                and not timing.has_propagated_clock
            )
            if not remap:
                self._setup_reference = None
            elif self._setup_reference is not None:
                # The native min/hold snapshot stays paired with its own contexts.
                table.timing_sparse = self._setup_reference.remap(table)
            self.sparse_timing_view = validate_timing_schema(table)
            if remap and self._setup_reference is None and self.sparse_timing_view is not None:
                self._setup_reference = SetupReference.capture(table)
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
        self._timing_carrier_dirty = False
        self._carrier_positions_synced = True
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

    @staticmethod
    def _resolve_buffer_arcs(pydb, missing_masters):
        from dreamplace.ops.physical_action.buffer_action import validate_buffer_pin_pair

        # A missing entry in an exported eligibility table is a non-buffer.
        # Only older tables without this column may infer pins from timing arcs.
        master_pins = getattr(pydb, "buffer_master_pins", None)
        if master_pins is not None:
            resolved = {}
            for master, index in missing_masters.items():
                pair = master_pins[index] if index < len(master_pins) else None
                if pair is None:
                    raise ValueError(f"non-buffer master {master!r}")
                resolved[master] = validate_buffer_pin_pair(pair)
            return resolved

        families = getattr(pydb, "buffer_main_type_candidate_indices", None)
        if families is not None:
            eligible = set(families)
            cells = pydb.flat_libcell_info
            for master, index in missing_masters.items():
                if index >= len(cells) or cells[index][1] not in eligible:
                    raise ValueError(f"non-buffer master {master!r}")

        ports_by_index = {}
        pin_starts = pydb.cell_id_2_libpin_id_start
        pin_names = pydb.flat_lib_pin_names
        for cell_index in missing_masters.values():
            start, end = int(pin_starts[cell_index]), int(pin_starts[cell_index + 1])
            ports_by_index[cell_index] = set(pin_names[start:end])

        arcs_by_index = {cell_index: set() for cell_index in ports_by_index}
        arc_starts = getattr(pydb, "cell_id_2_arc_id_start", None)
        source_ports = getattr(pydb, "flat_libarc_source_ports", None)
        sink_ports = getattr(pydb, "flat_libarc_sink_ports", None)
        if arc_starts is not None and source_ports is not None and sink_ports is not None:
            for cell_index, ports in ports_by_index.items():
                start, end = int(arc_starts[cell_index]), int(arc_starts[cell_index + 1])
                pairs = zip(source_ports[start:end], sink_ports[start:end], strict=True)
                arcs_by_index[cell_index].update(
                    (input_pin, output_pin)
                    for input_pin, output_pin in pairs
                    if input_pin in ports and output_pin in ports
                )
        else:
            for input_pin, output_pin, cell_index, *_ in pydb.flat_libarc_info:
                ports = ports_by_index.get(cell_index)
                if ports and input_pin in ports and output_pin in ports:
                    arcs_by_index[cell_index].add((input_pin, output_pin))
        resolved = {}
        for master, cell_index in missing_masters.items():
            pairs = arcs_by_index[cell_index]
            resolved[master] = next(iter(pairs)) if len(pairs) == 1 else None
        return resolved

    def buffer_actions(self, actions):
        from dreamplace.ops.physical_action.buffer_action import parse_declared_buffer_pins

        ordered_actions = sorted(enumerate(actions), key=_buffer_commit_order)
        if not ordered_actions:
            return []

        pydb = self.pydb
        cache = getattr(pydb, "_buffer_action_cache", None)
        if cache is None:
            libcell_index = {}
            for cell_index, name in enumerate(pydb.flat_libcell_names):
                libcell_index.setdefault(name, cell_index)
            cache = _BufferActionCache(
                occupied=frozenset(_occupied_buffer_names(chain(pydb.node_names, pydb.net_names))),
                libcell_index=libcell_index,
            )
            pydb._buffer_action_cache = cache

        rows = []
        occupied = cache.occupied
        arcs = cache.arcs
        sink_branches = {}
        counters = {}
        netlist = self.database.netlist
        for index, action in ordered_actions:
            declared = parse_declared_buffer_pins(action)
            sink_pins = list(action.get("downstream_pin_names") or [action["load_pin_name"]])
            net = action["net_name"]
            master = action["buffer_master_name"]
            if master not in cache.libcell_index:
                raise ValueError(f"{master!r} is not in list")
            if master not in arcs:
                requested_masters = (
                    row.get("buffer_master_name")
                    for _, row in ordered_actions
                    if row.get("action_kind") == "buffer_insert"
                )
                missing_masters = {
                    name: cache.libcell_index[name]
                    for name in requested_masters
                    if isinstance(name, str) and name in cache.libcell_index and name not in arcs
                }
                arcs.update(self._resolve_buffer_arcs(pydb, missing_masters))
            pins = arcs.get(master)
            if pins is None:
                raise ValueError(f"buffer master {master!r} has no unique input/output arc")
            if declared is not None and declared != pins:
                raise ValueError(
                    f"buffer pin mismatch for {master!r}: declared {declared!r}, expected {pins!r}"
                )
            input_pin, output_pin = pins
            name = _unique_buffer_name("buffer_coord", occupied, counters, netlist)
            downstream = _unique_buffer_name(f"{net}__buffer", occupied, counters, netlist)
            # A repeater on the same edge moves the loads again, even when
            # the depth is unchanged. Each load must have the same upstream.
            branches = sink_branches.setdefault(net, {})
            parents = {branches.get(pin, "") for pin in sink_pins}
            if len(parents) > 1:
                raise ValueError("buffer partition spans current branches")
            parent = next(iter(parents), "")
            if parent and _segment_index(action, "segment_tree_depth") < 0:
                raise ValueError("buffer load partition overlaps a prior action")
            for pin in sink_pins:
                branches[pin] = str(index)
            rows.append({
                "action_id": str(index), "parent_action_id": parent,
                "source_net": net, "instance_name": name, "net_name": downstream, "master": master,
                "input_pin": input_pin, "output_pin": output_pin, "sink_pins": sink_pins,
                "x": round(action["candidate_location_x_dbu"]),
                "y": round(action["candidate_location_y_dbu"]),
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
        inst_main_ids = pydb.inst_main_id
        _validate_ndarray_1d(cell_ids, "cell_ids")
        _validate_ndarray_1d(inst_main_ids, "inst_main_id")
        num_nodes = len(cell_ids)
        if num_nodes != len(inst_main_ids):
            raise ValueError("sizing target count does not match ECC PyPlaceDB nodes")
        if current_cell_ids is not None:
            if isinstance(current_cell_ids, np.ndarray) and current_cell_ids.ndim != 1:
                raise ValueError("current_cell_ids must be 1D")
            if len(current_cell_ids) != num_nodes:
                raise ValueError("sizing source count does not match target nodes")

        starts = libcell_offsets = None
        node_ids = []
        target_names = []
        for offset in range(0, num_nodes, _SIZING_CHUNK_SIZE):
            chunk = slice(offset, offset + _SIZING_CHUNK_SIZE)
            targets = _as_int64_1d(cell_ids[chunk], "cell_ids")
            families = _as_int64_1d(inst_main_ids[chunk], "inst_main_id")
            has_family = families >= 0
            invalid = ~has_family & (targets >= 0)
            changed = np.zeros(len(targets), dtype=bool)
            if has_family.any():
                if starts is None:
                    starts = _as_int64_1d(
                        pydb.main_id_2_cell_id_start, "main_id_2_cell_id_start",
                    )
                    if current_cell_ids is None:
                        libcell_offsets = pydb.inst_libcell_offset
                        if isinstance(libcell_offsets, np.ndarray) and libcell_offsets.ndim != 1:
                            raise ValueError("inst_libcell_offset must be 1D")
                        if len(libcell_offsets) != num_nodes:
                            raise ValueError(
                                "sizing offset count does not match ECC PyPlaceDB nodes"
                            )
                families = families[has_family]
                family_starts = starts[families]
                family_targets = targets[has_family]
                if current_cell_ids is None:
                    if isinstance(libcell_offsets, np.ndarray):
                        family_offsets = libcell_offsets[chunk][has_family]
                    else:
                        family_offsets = list(compress(libcell_offsets[chunk], has_family))
                    offsets = _as_int64_1d(family_offsets, "inst_libcell_offset")
                    int64 = np.iinfo(np.int64)
                    # Clamp offsets by sign to keep the bound calculations in range.
                    sum_overflow = (
                        (family_starts > int64.max - np.maximum(offsets, 0))
                        | (family_starts < int64.min - np.minimum(offsets, 0))
                    )
                    safe_offsets = np.where(sum_overflow, 0, offsets)
                    family_changed = sum_overflow | (
                        family_targets != (family_starts + safe_offsets)
                    )
                else:
                    if isinstance(current_cell_ids, np.ndarray):
                        family_current = current_cell_ids[chunk][has_family]
                    else:
                        family_current = list(compress(current_cell_ids[chunk], has_family))
                    current_ids = _as_int64_1d(family_current, "current_cell_ids")
                    family_changed = family_targets != current_ids
                changed[has_family] = family_changed
                invalid[has_family] = family_changed & (
                    (family_targets < family_starts)
                    | (family_targets >= starts[families + 1])
                    | (family_targets >= len(cell_master_names))
                )
            if invalid.any():
                local_id = int(invalid.argmax())
                node_id = offset + local_id
                if has_family[local_id]:
                    raise ValueError(f"node {node_id} sizing target is outside its Liberty family")
                raise ValueError(f"node {node_id} has no Liberty family")
            for local_id in np.flatnonzero(changed).tolist():
                node_ids.append(offset + local_id)
                target_names.append(cell_master_names[int(targets[local_id])])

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
        from dreamplace.ops.placeio_common.physical_mutation import apply_native_buffer_actions

        summary, complete = apply_native_buffer_actions(raw_db, actions, action_digest)
        if complete:
            PlaceIOFunction._promote(raw_db, supports_buffer_commit=True)
        return summary

    @staticmethod
    def read(params, data_manager):
        database = getattr(data_manager, "eccdb_database", data_manager)
        return EccdbPlaceIOBackend(database, params)

    @staticmethod
    def apply(raw_db, x, y):
        count = raw_db.session.apply_placement(x, y, "global")
        if count and raw_db.timing_enabled:
            # Mid-placement repair retains the columnar table across this call.
            # Refresh its immutable positions and oriented pin offsets from ECCDB.
            raw_db.pydb.refresh_positions(raw_db.session.physical_table())
        return count

    @staticmethod
    def refresh(raw_db, *, refresh_mode="full_rebuild", rebuild_mode="full_rebuild"):
        from dreamplace.replay_capture import capture_native_backend

        from .refresh import refresh

        result = refresh(raw_db, refresh_mode, rebuild_mode)
        capture_native_backend(raw_db, "topology_refresh_complete")
        return result
