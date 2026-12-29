from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace

from dreamplace.ops.placeio_common.backend_contract import ecc_backend_caps

from .backend_caps import DEFAULT_BACKEND_CAPS
from .export_options import PyDbExportOptions, resolve_flag
from .sparse_timing_schema import SparseTimingView
from .timing_schema import validate_timing_schema


@dataclass
class ECCPlaceIOBackend:
    """Native ecc-tools database plus the Python wrapper that owns it."""

    module: object
    workspace: str
    dm_inst: object
    pydb: object
    backend_caps: object = DEFAULT_BACKEND_CAPS
    timing_enabled: bool = False
    hold_enabled: bool = False
    timing_inputs: dict = field(default_factory=dict)
    route_num_bins_x: int = 512
    route_num_bins_y: int = 512
    with_routability: bool = False
    refresh_generation: int = 0
    export_options: PyDbExportOptions = PyDbExportOptions()
    sparse_timing_view: SparseTimingView | None = None
    refresh_invalidated_reason: str | None = None


def _module_from_data_manager(data_manager):
    module = getattr(data_manager, "ecc_module", data_manager)
    required = ("get_dmInst_ptr", "pydb", "write_placement_back", "def_save")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise TypeError("ecc backend requires ECCToolsModule methods: " + ", ".join(missing))
    return module


def _original_masters(pydb, resizes):
    """Save a complete undo set or leave validation to sparse sizing."""
    masters = getattr(pydb, "node_master_names", None)
    result = {}
    for resize in resizes:
        try:
            node = int(resize["node_id"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return {}
        if masters is not None and 0 <= node < len(masters) and masters[node]:
            result[node] = str(masters[node])
            continue

        families = getattr(pydb, "inst_main_id", None)
        starts = getattr(pydb, "main_id_2_cell_id_start", None)
        offsets = getattr(pydb, "inst_libcell_offset", None)
        names = getattr(pydb, "flat_libcell_names", None)
        if families is None or starts is None or offsets is None or names is None:
            return {}
        if not 0 <= node < len(families) or node >= len(offsets):
            return {}
        family = int(families[node])
        if not 0 <= family < len(starts) - 1:
            return {}
        cell_idx = int(starts[family]) + int(offsets[node])
        if not 0 <= cell_idx < len(names):
            return {}
        result[node] = str(names[cell_idx])
    return result


def _revert_repair_sizing(raw_db, originals, was_dirty):
    from .buffer_session import _sizing_write_complete

    # The carrier still describes the original cells. Sparse sizing would
    # filter out these targets as unchanged, so write the masters directly.
    try:
        summary = dict(raw_db.pydb.apply_sizing(list(originals), list(originals.values())) or {})
    except Exception as error:
        return {"status": "failed", "message": str(error)}
    if not _sizing_write_complete(summary, len(originals)):
        return {"status": "failed", "sizing": summary}
    if hasattr(raw_db, "_timing_carrier_dirty"):
        raw_db._timing_carrier_dirty = was_dirty
    return {"status": "reverted", "sizing": summary}


def _repair_rejection(raw_db, status, sizing, buffer, *, mutated, refresh, revert=None):
    refresh_summary = {"status": "skipped"}
    if mutated and refresh:
        from .timing_carrier import refresh_python_timing_carrier

        try:
            raw_db.pydb, refresh_summary = refresh_python_timing_carrier(raw_db)
        except Exception as error:
            refresh_summary = {"status": "failed", "message": str(error)}
    return {
        "status": status,
        "sizing": dict(sizing),
        "buffer": buffer,
        "refresh": refresh_summary,
        "native_db_mutated": mutated,
        "topology_mutated": mutated,
        "requires_refresh": mutated and refresh_summary.get("status") != "ok",
        **({"revert": revert} if revert is not None else {}),
    }


class PlaceIOFunction:
    @staticmethod
    def _promote(raw_db, **changes):
        raw_db.backend_caps = replace(raw_db.backend_caps, **changes)

    @staticmethod
    def _invalidate_timing(raw_db, reason):
        """Make a failed native refresh unusable to timing consumers.

        The native refresh destroys the old STA session before rebuilding it.
        Keeping the old PyPlaceDB after that point would let a caller run a
        forward/backward against a model whose native owner no longer exists.
        Geometry ownership remains available, but timing must be rebuilt from
        scratch before it can be enabled again.
        """
        destroy = getattr(raw_db.module, "destroy_place_timing", None)
        if callable(destroy):
            with suppress(Exception):
                destroy()
        raw_db.timing_enabled = False
        raw_db.pydb = None
        raw_db.sparse_timing_view = None
        raw_db.refresh_invalidated_reason = str(reason)
        PlaceIOFunction._promote(
            raw_db,
            has_sta=False,
            supports_sta_pydb=False,
            supports_apply_sizing=False,
            supports_buffer_commit=False,
            supports_committed_refresh=False,
            sta_state_status="invalidated_refresh_failure",
        )

    @staticmethod
    def read(params, data_manager):
        module = _module_from_data_manager(data_manager)
        workspace = str(getattr(data_manager, "dir_workspace", ""))
        with_sta = bool(getattr(params, "with_sta", False))
        route_num_bins_x = int(getattr(params, "route_num_bins_x", 512) or 512)
        route_num_bins_y = int(getattr(params, "route_num_bins_y", 512) or 512)
        with_routability = bool(getattr(params, "routability_opt_flag", False))
        export_options = PyDbExportOptions.from_params(params)
        timing_inputs = dict(getattr(params, "design_inputs", {}) or {})
        timing_summary = {}
        python_timing = with_sta and (
            resolve_flag(params, "repair_buffering_enable")
            or resolve_flag(params, "repair_buffering_midplace_enable")
        )
        if with_sta:
            method = (
                "prepare_placement_metadata"
                if python_timing and hasattr(module, "prepare_placement_metadata")
                else "prepare_place_timing"
            )
            prepare_timing = getattr(module, method, None)
            if not callable(prepare_timing):
                raise RuntimeError(f"ECC-Tools timing export requires {method}")
            timing_summary = dict(prepare_timing(timing_inputs) or {})
        timing_model_only = timing_summary.get("mode") == "model_only"
        # The metadata export can only express a single ideal clock without path
        # exceptions.  When the SDC exceeds that model the preparer falls back
        # to the full native constraint export, which must not clear the
        # endpoint arrays and must run the complete snapshot compiler.
        timing_metadata_only = (
            python_timing
            and not timing_model_only
            and bool(timing_summary.get("placement_metadata_supported", True))
        )
        dm_inst = module.get_dmInst_ptr()
        pydb_kwargs = dict(asdict(export_options))
        if timing_metadata_only:
            pydb_kwargs["timing_metadata_only"] = True
        else:
            pydb_kwargs["timing_model_only"] = timing_model_only
        pydb = module.pydb(
            dm_inst,
            route_num_bins_x,
            route_num_bins_y,
            with_routability,
            with_sta=with_sta,
            **pydb_kwargs,
        )
        # Qualify the native export before the carrier rebuild replaces the
        # runtime arc schedule; the sparse base identities describe the export,
        # not the committed carrier.
        sparse_timing_view = validate_timing_schema(pydb) if with_sta else None
        if bool(getattr(params, "timing_hold_enabled", False)):
            from .hold_schema import read_hold_timing_schema

            # Validate the independent min payload before any placement model
            # is constructed. A setup-only PyPlaceDB must never be accepted as
            # a hold-capable runtime by accident.
            hold_data = read_hold_timing_schema(pydb)
            timing_summary["hold_schema_version"] = 2
            timing_summary["hold_context_count"] = len(hold_data.contexts)
        if python_timing:
            from .library_metadata import attach_repair_library_source
            from .timing_carrier import CommittedTimingPyDB

            pydb = CommittedTimingPyDB(
                pydb,
                pydb,
                recovery_rat_is_capture_deadline=timing_metadata_only,
                preserve_sparse=not timing_metadata_only,
            )
            attach_repair_library_source(pydb, params, timing_inputs)
            sparse_timing_view = (
                None if timing_metadata_only else getattr(pydb, "sparse_timing_view", None)
            )
        raw_db = ECCPlaceIOBackend(
            module=module,
            workspace=workspace,
            dm_inst=dm_inst,
            pydb=pydb,
            backend_caps=ecc_backend_caps(
                timing=with_sta,
                parasitics_initialization=timing_summary.get("parasitics_initialization"),
            ),
            timing_enabled=with_sta,
            hold_enabled=bool(getattr(params, "timing_hold_enabled", False)),
            timing_inputs=timing_inputs,
            route_num_bins_x=route_num_bins_x,
            route_num_bins_y=route_num_bins_y,
            with_routability=with_routability,
            export_options=export_options,
            sparse_timing_view=sparse_timing_view,
        )
        if python_timing:
            PlaceIOFunction._promote(
                raw_db,
                sta_reference_role="dreamplace_timing_propagation",
                sta_state_status=(
                    "python_timing_metadata_ready"
                    if timing_metadata_only
                    else "python_timing_native_constraints"
                ),
            )
        return raw_db

    @staticmethod
    def pydb(raw_db):
        return raw_db.pydb

    @staticmethod
    def dm_inst(raw_db):
        return raw_db.dm_inst

    @staticmethod
    def backend_caps(raw_db=None):
        if isinstance(raw_db, ECCPlaceIOBackend):
            return raw_db.backend_caps.to_dict()
        return DEFAULT_BACKEND_CAPS.to_dict()

    @staticmethod
    def apply(raw_db, node_x, node_y):
        from .timing_carrier import sync_carrier_positions

        raw_db.module.write_placement_back(raw_db.dm_inst, node_x, node_y)
        sync_carrier_positions(raw_db, node_x, node_y)

    @staticmethod
    def write_def(raw_db, filename):
        return raw_db.module.def_save(filename)

    @staticmethod
    def write_tcl(raw_db, filename):
        return raw_db.module.tcl_save(filename)

    @staticmethod
    def write_verilog(raw_db, filename):
        return raw_db.module.verilog_save(filename)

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
        cross_family_sources = []
        cross_family_targets = []
        for node_id, target_id in enumerate(cell_ids):
            target_id = int(target_id)
            main_id = int(pydb.inst_main_id[node_id])
            if main_id < 0:
                if target_id >= 0:
                    raise ValueError(f"node {node_id} has no Liberty family")
                continue
            start = int(pydb.main_id_2_cell_id_start[main_id])
            end = int(pydb.main_id_2_cell_id_start[main_id + 1])
            source_id = start + int(pydb.inst_libcell_offset[node_id])
            current_id = source_id if current_cell_ids is None else int(current_cell_ids[node_id])
            if target_id == current_id:
                continue
            if target_id < 0 or target_id >= len(cell_master_names):
                raise ValueError(f"node {node_id} sizing target is outside its Liberty family")
            if not start <= target_id < end:
                if current_id != source_id:
                    raise ValueError("cross-family buffer sizing requires the current PyDB source")
                cross_family_sources.append(source_id)
                cross_family_targets.append(target_id)
            node_ids.append(node_id)
            target_names.append(cell_master_names[target_id])
        if not node_ids:
            return {"ok": True, "accepted_count": 0, "requested_count": 0, "rejected_count": 0}
        if cross_family_sources:
            from .library_metadata import validate_buffer_resize_pairs

            validate_buffer_resize_pairs(
                pydb, cross_family_sources, cross_family_targets, cell_master_names
            )
        try:
            summary = dict(pydb.apply_sizing(node_ids, target_names) or {})
        except AttributeError as exc:
            raise RuntimeError("ECC native PyPlaceDB has no sizing transaction") from exc
        summary["requested_count"] = len(node_ids)
        if bool(summary.get("ok")) and int(summary.get("accepted_count", 0) or 0) == len(node_ids):
            PlaceIOFunction._promote(raw_db, supports_apply_sizing=True)
            from dreamplace.replay_capture import capture_native_backend

            capture_native_backend(raw_db, "sizing_committed", summary)
        return summary

    @staticmethod
    def apply_sparse_sizing(raw_db, resizes, cell_master_names=None):
        if not raw_db.timing_enabled:
            raise RuntimeError("ECC backend does not support sizing writeback")
        if not resizes:
            return {"ok": True, "accepted_count": 0, "requested_count": 0, "rejected_count": 0}
        pydb = raw_db.pydb
        if cell_master_names is None:
            cell_master_names = pydb.flat_libcell_names
        num_masters = len(cell_master_names)
        num_nodes = len(pydb.inst_main_id)
        node_ids = []
        target_names = []
        cross_family_sources = []
        cross_family_targets = []
        for item in resizes:
            node_id = int(item["node_id"])
            target_id = int(
                item["target_cell_index"]
                if "target_cell_index" in item
                else item["new_cell_id"]
            )
            if node_id < 0 or node_id >= num_nodes:
                raise ValueError(f"node {node_id} is outside ECC PyPlaceDB nodes")
            main_id = int(pydb.inst_main_id[node_id])
            if main_id < 0:
                raise ValueError(f"node {node_id} has no Liberty family")
            start = int(pydb.main_id_2_cell_id_start[main_id])
            end = int(pydb.main_id_2_cell_id_start[main_id + 1])
            source_id = start + int(pydb.inst_libcell_offset[node_id])
            if target_id == source_id:
                continue
            if target_id < 0 or target_id >= num_masters:
                raise ValueError(f"node {node_id} sizing target is outside its Liberty family")
            if not start <= target_id < end:
                cross_family_sources.append(source_id)
                cross_family_targets.append(target_id)
            node_ids.append(node_id)
            target_names.append(str(cell_master_names[target_id]))
        if not node_ids:
            return {"ok": True, "accepted_count": 0, "requested_count": 0, "rejected_count": 0}
        if cross_family_sources:
            from .library_metadata import validate_buffer_resize_pairs

            validate_buffer_resize_pairs(
                pydb, cross_family_sources, cross_family_targets, cell_master_names
            )
        try:
            summary = dict(pydb.apply_sizing(node_ids, target_names) or {})
        except AttributeError as exc:
            raise RuntimeError("ECC native PyPlaceDB has no sizing transaction") from exc
        summary["requested_count"] = len(node_ids)
        if bool(summary.get("ok")) and int(summary.get("accepted_count", 0) or 0) == len(node_ids):
            PlaceIOFunction._promote(raw_db, supports_apply_sizing=True)
            from dreamplace.replay_capture import capture_native_backend

            capture_native_backend(raw_db, "sizing_committed", summary)
        return summary

    @staticmethod
    def apply_buffer_actions(raw_db, actions, action_digest):
        if not raw_db.timing_enabled:
            raise RuntimeError("ECC backend does not support buffer commit")
        from dreamplace.ops.physical_action.buffer_action import (
            finalize_buffer_commit_summary,
        )

        action_list = list(actions)
        try:
            raw_summary = dict(
                raw_db.pydb.apply_buffer_actions(action_list, action_digest) or {}
            )
        except AttributeError as exc:
            raise RuntimeError("ECC native PyPlaceDB has no buffer transaction") from exc
        summary, complete = finalize_buffer_commit_summary(
            raw_summary,
            expected_count=len(action_list),
            fill_missing_requested=True,
            removing=all(a.get("action_kind") == "buffer_remove" for a in action_list),
        )
        if complete:
            PlaceIOFunction._promote(raw_db, supports_buffer_commit=True)
        return summary

    @staticmethod
    def apply_repair_design(raw_db, plan, *, refresh=True, profile=None):
        """Apply one native ``repair_design`` plan.

        Resizes are committed first through the existing batch sizing
        transaction, then buffer inserts through ``apply_buffer_actions``.
        The caller may defer ``refresh`` when it wants to evaluate a fresh DEF
        reload instead of the in-memory re-export path.
        """

        if not raw_db.timing_enabled:
            raise RuntimeError("ECC backend does not support repair_design commit")
        from .buffer_session import (
            _sizing_write_complete,
            _write_mutated,
            action_digest,
        )
        from .repair_profile import measure_phase
        from .timing_carrier import require_carrier_schema

        require_carrier_schema(raw_db.pydb)
        pydb = raw_db.pydb
        resizes = list(plan.get("resizes", ()) or ())
        actions = list(plan.get("actions", ()) or ())
        # Validate serialization before a mixed plan can change any masters.
        digest = action_digest(actions) if actions else None
        originals = _original_masters(pydb, resizes) if actions and resizes else {}
        was_dirty = getattr(raw_db, "_timing_carrier_dirty", False)
        sizing_summary = {"ok": True, "accepted_count": 0, "requested_count": 0}
        if resizes:
            with measure_phase(profile, "native_sizing_commit_ms"):
                if PlaceIOFunction.apply_sizing is _DEFAULT_APPLY_SIZING:
                    sizing_summary = PlaceIOFunction.apply_sparse_sizing(
                        raw_db, resizes, getattr(pydb, "flat_libcell_names", None),
                    )
                else:
                    cell_ids = []
                    for node_id, main_id in enumerate(pydb.inst_main_id):
                        main_id = int(main_id)
                        if main_id < 0:
                            cell_ids.append(-1)
                            continue
                        cell_ids.append(
                            int(pydb.main_id_2_cell_id_start[main_id])
                            + int(pydb.inst_libcell_offset[node_id])
                        )
                    for resize in resizes:
                        cell_ids[int(resize["node_id"])] = int(resize["target_cell_index"])
                    sizing_summary = PlaceIOFunction.apply_sizing(
                        raw_db,
                        cell_ids,
                        list(pydb.flat_libcell_names),
                    )
            if profile is not None:
                profile.commits["sizing"] = dict(sizing_summary)
            if not _sizing_write_complete(sizing_summary, len(resizes)):
                return _repair_rejection(
                    raw_db, "resize_rejected", sizing_summary, {"status": "skipped"},
                    mutated=_write_mutated(sizing_summary), refresh=refresh,
                )

        buffer_summary = {"status": "skipped", "accepted_count": 0}
        if actions:
            from dreamplace.ops.physical_action.buffer_action import (
                finalize_buffer_commit_summary,
            )

            with measure_phase(profile, "native_buffer_commit_ms"):
                raw_buffer_summary = dict(
                    PlaceIOFunction.apply_buffer_actions(raw_db, actions, digest) or {}
                )
            buffer_summary, buffer_complete = finalize_buffer_commit_summary(
                raw_buffer_summary,
                expected_count=len(actions),
            )
            if profile is not None:
                profile.commits["buffer"] = buffer_summary
            if not buffer_complete:
                buffer_mutated = _write_mutated(buffer_summary)
                revert = None
                # A partial insertion can change node IDs under the saved resizes.
                if originals and not buffer_mutated:
                    revert = _revert_repair_sizing(raw_db, originals, was_dirty)
                    mutated = revert["status"] != "reverted"
                else:
                    mutated = buffer_mutated or bool(resizes)
                return _repair_rejection(
                    raw_db, "buffer_rejected", sizing_summary, buffer_summary,
                    mutated=mutated, refresh=refresh, revert=revert,
                )

        refresh_summary = {"status": "skipped"}
        if refresh:
            from .timing_carrier import (
                apply_inplace_carrier_sizing,
                refresh_python_timing_carrier,
            )

            inplace = (
                apply_inplace_carrier_sizing(raw_db, resizes, profile=profile)
                if not actions and resizes
                else None
            )
            if inplace is not None:
                new_pydb, refresh_summary = inplace
            else:
                new_pydb, refresh_summary = refresh_python_timing_carrier(raw_db)
            raw_db.pydb = new_pydb
            from dreamplace.replay_capture import capture_native_backend

            capture_native_backend(raw_db, "topology_refresh_complete")
        return {
            "status": "committed",
            "sizing": dict(sizing_summary),
            "buffer": buffer_summary,
            "refresh": dict(refresh_summary or {}),
            "requires_refresh": bool(refresh is False),
        }

    @staticmethod
    def refresh(raw_db, *, refresh_mode="full_rebuild", rebuild_mode="full_rebuild"):
        from .timing_carrier import CommittedTimingPyDB, refresh_python_timing_carrier

        if refresh_mode == "python_carrier" or isinstance(raw_db.pydb, CommittedTimingPyDB):
            if (
                refresh_mode not in {"full_rebuild", "python_carrier"}
                or rebuild_mode != "full_rebuild"
            ):
                raise ValueError("Python timing carrier refresh requires full_rebuild")
            result = refresh_python_timing_carrier(raw_db)
        else:
            from .refresh import RefreshController

            result = RefreshController.refresh(
                raw_db,
                refresh_mode=refresh_mode,
                rebuild_mode=rebuild_mode,
            )
        from dreamplace.replay_capture import capture_native_backend

        capture_native_backend(raw_db, "topology_refresh_complete")
        return result


_DEFAULT_APPLY_SIZING = PlaceIOFunction.apply_sizing
