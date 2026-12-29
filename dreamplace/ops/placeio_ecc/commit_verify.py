"""Transport physical writes and Python TP observations to native verification.

C++ owns grouping, acceptance, rollback and retry decisions. Python supplies
only the existing placeio_ecc database and TimingPropagation boundaries.
"""

from .buffer_session import (
    _buffer_write_complete,
    _sizing_write_complete,
    _write_failure,
    _write_mutated,
    action_digest,
)
from .repair_profile import measure_phase
from .timing_carrier import refresh_python_timing_carrier, require_carrier_schema

ARTIFACT = "placeio_ecc_commit_verified_buffers"
ARTIFACT_VERSION = 2


def timing_reader(pydb, *, config=None):
    """Evaluate a fresh physical timing carrier with Python TimingPropagation."""
    from ..rebuffer.timing_model import RebufferTimingModel
    from ..rebuffer.timing_profile import placement_timing_kwargs
    from .electrical_observation import electrical_observation

    resolved = dict(config or {})
    model = RebufferTimingModel(pydb, **placement_timing_kwargs(resolved))
    return {
        **model.baseline.as_dict(),
        "electrical": electrical_observation(
            model,
            max_fanout=resolved.get("max_fanout", 32),
            cap_margin=resolved.get("cap_margin", 0.0),
            slew_margin=resolved.get("slew_margin", 0.0),
        ),
    }


def commit_buffer_actions_verified(
    raw_db,
    actions,
    *,
    chunk_size=0,
    wns_margin_ps=0.0,
    tns_margin_ps=0.0,
    reader=timing_reader,
    profile=None,
):
    """Verify complete native trees, preserving chains across source nets."""
    from ..placeio_eccdb import EccdbPlaceIOBackend
    from ..rebuffer import rebuffer_cpp
    from .place_io import PlaceIOFunction

    is_eccdb = isinstance(raw_db, EccdbPlaceIOBackend)
    recovery_state = None
    saved_setup_ref = None

    def apply_buffers(items, *, prior_resizes=()):
        with measure_phase(profile, "native_buffer_commit_ms"):
            digest = action_digest(items)
            if recovery_state == "needs_revert":
                summary = raw_db.remove_committed_buffers(items, digest)
            else:
                summary = dict(PlaceIOFunction.apply_buffer_actions(raw_db, items, digest))
        removing = bool(items and items[0].get("action_kind") == "buffer_remove")
        if _buffer_write_complete(summary, len(items), removing=removing):
            return summary

        if not int(summary.get("accepted_count", 0) or 0):
            summary["committed_buffer_instance_names"] = []
        buf_write_mutated = _write_mutated(summary)
        summary.update(_write_failure(summary, len(items), prior_changes=len(prior_resizes)))
        if not summary["native_db_mutated"]:
            summary["status"] = "rejected"
        if prior_resizes:
            # Untracked topology changes can invalidate resize node IDs.
            # Withhold all undo records so C++ refreshes the actual state.
            if buf_write_mutated and not summary.get("committed_buffer_instance_names"):
                return {**summary, "accepted_count": 0, "committed_resizes": []}
            summary["committed_resizes"] = prior_resizes
        return summary

    def apply(values):
        nonlocal recovery_state
        items = list(values or ())
        if recovery_state != "needs_revert":
            return apply_items(items)
        # Only a complete physical undo authorizes the next refresh to
        # re-enable timing. C++ also calls refresh after failed writes.
        try:
            summary = apply_items(items)
        finally:
            recovery_state = None
        if _buffer_write_complete(summary, len(items), removing=True):
            recovery_state = "ready_for_refresh"
        return summary

    def apply_items(items):
        resize_kinds = {"resize_cell", "resize_revert"}
        resize_items = [item for item in items if item.get("action_kind") in resize_kinds]
        buffer_items = [item for item in items if item.get("action_kind") not in resize_kinds]
        if not resize_items:
            return apply_buffers(buffer_items)
        is_revert = resize_items[0]["action_kind"] == "resize_revert"
        buffer_summary = {
            "status": "accepted",
            "accepted_count": 0,
            "removed_count": 0,
            "rejected_count": 0,
            "failed_count": 0,
            "committed_buffer_instance_names": [],
        }
        if is_revert and buffer_items:
            buffer_summary = apply_buffers(buffer_items)
            if buffer_summary["status"] not in {"accepted", "ok"}:
                return buffer_summary
            # Removal can renumber nodes. EccDB can export just geometry here,
            # leaving the verifier to refresh timing once after all reversions.
            if not is_eccdb and refresh().get("status") != "ok":
                return {
                    **buffer_summary,
                    **_write_failure(buffer_summary, len(buffer_items)),
                    "status": "refresh_failed",
                }
        name_to_id: dict[str, int] | None
        if is_revert and is_eccdb and (buffer_items or raw_db.pydb is None):
            geometry = raw_db.session.physical_table(fresh=True)
            name_to_id = {name: i for i, name in enumerate(geometry.node_names)}
        else:
            name_to_id = getattr(raw_db.pydb, "node_name2id_map", None)
        by_node = {}
        node_order = []
        for item in resize_items:
            if name_to_id is not None and item.get("instance_name"):
                item = {**item, "node_id": name_to_id[item["instance_name"]]}
            node_id = int(item["node_id"])
            if node_id not in by_node:
                by_node[node_id] = dict(item)
                node_order.append(node_id)
            else:
                prev = by_node[node_id]
                merged = dict(item)
                if "previous_cell_index" in prev:
                    merged["previous_cell_index"] = prev["previous_cell_index"]
                if "previous_master_name" in prev:
                    merged["previous_master_name"] = prev["previous_master_name"]
                by_node[node_id] = merged
        dedup_resizes = [by_node[nid] for nid in node_order]
        committed_resizes = []
        if dedup_resizes:
            with measure_phase(profile, "native_sizing_commit_ms"):
                recovering = recovery_state == "needs_revert"
                if is_revert and (recovering or hasattr(raw_db.pydb, "apply_sizing")):
                    node_ids = [int(item["node_id"]) for item in dedup_resizes]
                    target_names = [str(item["target_master_name"]) for item in dedup_resizes]
                    write = raw_db.revert_sizing if recovering else raw_db.pydb.apply_sizing
                    sizing_summary = dict(write(node_ids, target_names) or {})
                else:
                    sizing_summary = dict(
                        PlaceIOFunction.apply_sparse_sizing(raw_db, dedup_resizes) or {}
                    )
            if not _sizing_write_complete(sizing_summary, len(dedup_resizes)):
                removed = int(buffer_summary.get("removed_count", 0) or 0)
                failure = _write_failure(sizing_summary, len(dedup_resizes), prior_changes=removed)
                # Without confirmed undo records, C++ uses failed_count to
                # refresh timing instead of attempting a partial rollback.
                return {
                    **sizing_summary,
                    **failure,
                    "status": "failed" if failure["native_db_mutated"] else "rejected",
                    "accepted_count": 0,
                    "removed_count": removed,
                    "rejected_count": 0 if failure["native_db_mutated"] else len(items),
                    "committed_buffer_instance_names": [],
                    "committed_resizes": [],
                }
            if not is_revert:
                pydb = raw_db.pydb
                for item in dedup_resizes:
                    node_id = int(item["node_id"])
                    prev_idx = item.get("previous_cell_index")
                    if prev_idx is None:
                        main_id = int(pydb.inst_main_id[node_id])
                        prev_idx = (
                            int(pydb.main_id_2_cell_id_start[main_id])
                            + int(pydb.inst_libcell_offset[node_id])
                        )
                    prev_name = item.get("previous_master_name") or str(
                        pydb.flat_libcell_names[int(prev_idx)]
                    )
                    committed_resizes.append(
                        {
                            "node_id": node_id,
                            "instance_name": str(
                                item.get("instance_name") or pydb.node_names[node_id]
                            ),
                            "previous_cell_index": int(prev_idx),
                            "previous_master_name": str(prev_name),
                            "target_cell_index": int(item["target_cell_index"]),
                            "target_master_name": str(item["target_master_name"]),
                        }
                    )

        if buffer_items and not is_revert:
            buffer_summary = apply_buffers(buffer_items, prior_resizes=committed_resizes)
            if buffer_summary["status"] not in {"accepted", "ok"}:
                return buffer_summary
        if is_revert:
            return {
                **buffer_summary,
                "status": "accepted",
                "removed_count": int(buffer_summary.get("removed_count", 0) or 0)
                + len(dedup_resizes),
            }
        return {
            **buffer_summary,
            "status": "accepted",
            "accepted_count": int(buffer_summary.get("accepted_count", 0) or 0)
            + len(resize_items),
            "committed_buffer_instance_names": list(
                buffer_summary.get("committed_buffer_instance_names", ()) or ()
            ),
            "committed_resizes": committed_resizes,
        }

    def refresh():
        nonlocal recovery_state, saved_setup_ref
        kwargs = {"profile": profile} if profile is not None else {}
        was_timing_enabled = bool(getattr(raw_db, "timing_enabled", False))
        setup_ref = getattr(raw_db, "_setup_reference", None)
        recovering = recovery_state == "ready_for_refresh"
        if recovering:
            recovery_state = None
            raw_db.timing_enabled = True
            raw_db._setup_reference = saved_setup_ref
            saved_setup_ref = None
        try:
            _, summary = refresh_python_timing_carrier(raw_db, **kwargs)
        except Exception:
            if recovering and raw_db.pydb is None:
                raw_db.timing_enabled = False
                raw_db._setup_reference = None
            elif is_eccdb and was_timing_enabled and raw_db.pydb is None:
                recovery_state = "needs_revert"
                saved_setup_ref = setup_ref
            raise
        return dict(summary)

    def counts():
        return {
            "nodes": len(raw_db.pydb.node_names),
            "pins": len(raw_db.pydb.pin_names),
            "nets": len(raw_db.pydb.net_names),
        }

    result = dict(
        rebuffer_cpp.run_verified_buffer_commit(
            [dict(action) for action in actions or ()],
            lambda: require_carrier_schema(raw_db.pydb),
            apply,
            refresh,
            lambda: dict(reader(raw_db.pydb)),
            counts,
            action_digest,
            chunk_size=int(chunk_size),
            wns_margin_ps=float(wns_margin_ps),
            tns_margin_ps=float(tns_margin_ps),
        )
    )
    # Preserve the historical timing_after schema for callers that compare
    # TimingSnapshot dictionaries; the native verifier keeps the richer
    # electrical observation in a sibling field and in each chunk record.
    for field in ("timing_before", "timing_after"):
        value = result.get(field)
        if isinstance(value, dict) and "electrical" in value:
            result[f"{field}_electrical"] = value.pop("electrical")
    result.update(
        artifact=ARTIFACT,
        artifact_version=ARTIFACT_VERSION,
        timing_evaluator="dreamplace_timing_propagation_after_native_commit",
        refresh_deferred=False,
        ecc_sta_run=False,
        external_sta_run=False,
    )
    return result


__all__ = ["ARTIFACT", "commit_buffer_actions_verified", "timing_reader"]
