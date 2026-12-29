"""Commit boundary for a shadow buffer overlay in the ECC placement backend."""

from dreamplace.ops.physical_action.buffer_action import (
    commit_count,
    finalize_buffer_commit_summary,
    parse_nonnegative_int,
)

from .buffer_overlay import BufferOverlay, action_digest
from .place_io import PlaceIOFunction

ARTIFACT = "placeio_ecc_buffer_session"
ARTIFACT_VERSION = 1


def _buffer_write_complete(summary, expected, *, removing):
    # ECCDB counts removals separately. Legacy inserts may omit "ok".
    count_key = "removed_count" if removing else "accepted_count"
    return (
        summary.get("status") in {"accepted", "ok"}
        and summary.get("ok") is not False
        and int(summary.get(count_key, 0) or 0) == expected
        and not int(summary.get("failed_count", 0) or 0)
        and not int(summary.get("rejected_count", 0) or 0)
    )


def _sizing_write_complete(summary, expected):
    return (
        bool(summary.get("ok"))
        and int(summary.get("accepted_count", 0) or 0) == expected
        and not int(summary.get("failed_count", 0) or 0)
        and not int(summary.get("rejected_count", 0) or 0)
        and summary.get("status") not in {"failed", "rejected"}
    )


def _write_mutated(summary):
    """Account for native changes even when an exception reports zero accepts."""
    return bool(
        any(
            parse_nonnegative_int(summary.get(key))
            for key in (
                "accepted_count", "accepted_action_count", "removed_count",
                "failed_count", "failed_action_count",
            )
        )
        or summary.get("native_db_mutated")
        or summary.get("topology_mutated")
        or summary.get("requires_refresh")
        or summary.get("refresh_required")
        # A zero-write response downgraded by the completeness check is
        # still safe to undo. A native failure may have changed the DB.
        or (
            summary.get("status") == "failed"
            and summary.get("reason") != "incomplete_buffer_commit"
        )
    )


def _write_failure(summary, expected, *, prior_changes=0):
    failed = commit_count(summary, "failed_action_count", "failed_count") or 0
    write_mutated = _write_mutated(summary)
    mutated = write_mutated or prior_changes > 0
    failed_total = max(failed, expected if write_mutated else 0, prior_changes)
    return {
        "ok": False,
        "status": "failed" if mutated else "rejected",
        "native_db_mutated": mutated,
        "topology_mutated": mutated,
        "requires_refresh": mutated,
        "refresh_required": mutated,
        "failed_count": failed_total,
        "failed_action_count": failed_total,
    }


def _session_counts(requested, *, resized=0, inserted=0, removed=0):
    """Session totals include every completed action, including base removals."""
    accepted = resized + inserted + removed
    return {
        "requested_action_count": requested,
        "accepted_count": accepted,
        "accepted_action_count": accepted,
        "removed_count": removed,
        "inserted_count": inserted,
        "resized_count": resized,
    }


class PlaceIOBufferSession:
    """Shadow transaction over one ``ECCPlaceIOBackend``.

    ``apply``/``evaluate``/``checkpoint``/``restore``/``rollback`` only touch
    the Python overlay.  The native database changes only in ``commit``.
    """

    def __init__(self, raw_db, *, timing_model=None):
        if raw_db is None or not hasattr(raw_db, "pydb"):
            raise ValueError("PlaceIOBufferSession requires an ECC raw_db")
        self.raw_db = raw_db
        self.timing_model = timing_model
        self.base_pydb = None
        self.overlay = None
        self.state = "new"
        self._commit_summary = None

    def _require_open(self):
        if self.state != "open":
            raise RuntimeError(f"buffer session is {self.state}; begin() must be called first")

    def begin(self):
        if self.state in {"open", "committed"}:
            return {
                "status": "already_begun" if self.state == "open" else "already_committed",
                "base_pydb_id": id(self.base_pydb),
                "state": self.state,
            }
        self.base_pydb = self.raw_db.pydb
        self.overlay = BufferOverlay(
            self.base_pydb,
            timing_model=self.timing_model,
        )
        if hasattr(self.timing_model, "bind_overlay"):
            self.timing_model.bind_overlay(self.overlay)
        self.state = "open"
        self._commit_summary = None
        return {
            "status": "ok",
            "base_pydb_id": id(self.base_pydb),
            "state": self.state,
            "refresh_generation": int(getattr(self.raw_db, "refresh_generation", 0) or 0),
        }

    def apply(self, actions, *, transactional=True):
        self._require_open()
        return self.overlay.apply(actions, transactional=transactional)

    def record_candidate(self, net_id, observation, state):
        self._require_open()
        return self.overlay.record_native_candidate(net_id, observation, state)

    def record_action_state(self, net_id, action_id, state):
        self._require_open()
        return self.overlay.record_native_action_state(net_id, action_id, state)

    def seed(self, actions):
        self._require_open()
        return self.overlay.seed(actions)

    def strip_net(self, net_name=None):
        """Remove session-inserted buffers before commit (P6 foundation)."""

        self._require_open()
        return self.overlay.remove_session_buffers(net_name)

    def replace_session_tree(self, net_name, actions):
        self._require_open()
        return self.overlay.replace_session_tree(net_name, actions)

    def remove_base_buffers(self, instance_names, *, net_name=None):
        """Plan removal of buffers that already exist in the base PyPlaceDB."""

        self._require_open()
        return self.overlay.remove_base_buffers(instance_names, net_name=net_name)

    def evaluate(self):
        self._require_open()
        if self.timing_model is None:
            return {
                "status": "unsupported",
                "reason": "timing_model_required",
                "epoch": self.overlay.epoch,
            }
        if callable(self.timing_model):
            result = self.timing_model(self.base_pydb, self.overlay)
        elif hasattr(self.timing_model, "evaluate"):
            result = self.timing_model.evaluate(self.base_pydb, self.overlay)
        else:
            raise TypeError("timing_model must be callable or provide evaluate()")
        return dict(result or {})

    def checkpoint(self, label=""):
        self._require_open()
        return self.overlay.checkpoint(label)

    def release_checkpoint(self, checkpoint_id):
        self._require_open()
        return self.overlay.release_checkpoint(checkpoint_id)

    def restore(self, checkpoint_id):
        self._require_open()
        result = self.overlay.restore(checkpoint_id)
        if hasattr(self.timing_model, "sync_overlay_state"):
            self.timing_model.sync_overlay_state(self.overlay)
        return result

    def export_actions(self):
        self._require_open()
        return self.overlay.commit_actions()

    def rollback(self):
        if self.state == "committed":
            return {
                "status": "already_committed",
                "reason": "native_commit_has_already_happened",
            }
        if self.overlay is None:
            return {"status": "not_started"}
        result = self.overlay.rollback()
        result["base_pydb_id"] = id(self.base_pydb)
        result["pydb_identity_preserved"] = self.raw_db.pydb is self.base_pydb
        self.state = "rolled_back"
        return result

    def commit(self):
        if self.state == "committed":
            return {
                "status": "already_committed",
                "reason": "buffer_session_is_idempotent",
                "commit_summary": dict(self._commit_summary or {}),
            }
        self._require_open()
        if self.overlay.base_removals and self.overlay.actions:
            raise ValueError(
                "mixed base buffer removal and insert commit is not supported; "
                "commit removals, refresh, then start a new session"
            )
        base_removals = list(self.overlay.base_removals)
        actions = self.overlay.commit_actions()
        digest = action_digest(actions)
        if not actions:
            self.state = "committed"
            self._commit_summary = {
                "status": "skipped",
                "reason": "no_actions",
                **_session_counts(0),
                "action_digest": digest,
            }
            return dict(self._commit_summary)

        from .timing_carrier import refresh_python_timing_carrier, require_carrier_schema

        require_carrier_schema(self.raw_db.pydb)
        resize_actions = [
            action for action in actions if action.get("action_kind") == "resize_cell"
        ]
        buffer_actions = [
            action for action in actions if action.get("action_kind") != "resize_cell"
        ]
        if resize_actions:
            sizing_summary = dict(
                PlaceIOFunction.apply_sparse_sizing(self.raw_db, resize_actions) or {}
            )
            if not _sizing_write_complete(sizing_summary, len(resize_actions)):
                self.state = "commit_failed"
                return {
                    **_write_failure(sizing_summary, len(resize_actions)),
                    **_session_counts(
                        len(actions),
                        resized=parse_nonnegative_int(sizing_summary.get("accepted_count")) or 0,
                    ),
                    "action_digest": digest,
                    "sizing": sizing_summary,
                }
        if buffer_actions:
            summary, complete = finalize_buffer_commit_summary(
                PlaceIOFunction.apply_buffer_actions(
                    self.raw_db,
                    buffer_actions,
                    action_digest(buffer_actions) if resize_actions else digest,
                )
                or {},
                expected_count=len(buffer_actions),
                removing=bool(base_removals),
            )
            if not complete:
                self.state = "commit_failed"
                accepted = commit_count(summary, "accepted_action_count", "accepted_count") or 0
                return {
                    **summary,
                    **_session_counts(
                        len(actions),
                        resized=len(resize_actions),
                        inserted=0 if base_removals else accepted,
                        removed=parse_nonnegative_int(summary.get("removed_count")) or 0,
                    ),
                    **_write_failure(
                        summary, len(buffer_actions), prior_changes=len(resize_actions)
                    ),
                    "action_digest": digest,
                }
        else:
            summary = {
                "status": "accepted",
                "ok": True,
                "rejected_action_count": 0,
                "failed_action_count": 0,
            }

        summary.update(
            _session_counts(
                len(actions),
                resized=len(resize_actions),
                inserted=0 if base_removals else len(buffer_actions),
                removed=len(base_removals),
            ),
            action_digest=digest,
        )
        # The native transaction has already completed. A failed graph
        # refresh must not allow this session to insert the same batch again.
        self.state = "committed"
        try:
            new_pydb, refresh_summary = refresh_python_timing_carrier(self.raw_db)
        except (RuntimeError, ValueError, LookupError, TypeError, AttributeError) as error:
            summary.update(
                status="refresh_failed",
                ok=False,
                native_db_mutated=True,
                topology_mutated=True,
                requires_refresh=True,
                refresh_required=True,
                refresh={"status": "failed", "message": str(error)},
            )
            self._commit_summary = summary
            return dict(summary)
        self.base_pydb = new_pydb
        summary.update(
            {
                "status": "committed",
                "requires_refresh": False,
                "refresh_required": False,
                "refresh_generation": int(getattr(self.raw_db, "refresh_generation", 0) or 0),
                "refresh": dict(refresh_summary or {}),
                "pydb_replaced": self.raw_db.pydb is new_pydb,
            }
        )
        self._commit_summary = summary
        return dict(summary)

    def summary(self):
        return {
            "artifact": ARTIFACT,
            "artifact_version": ARTIFACT_VERSION,
            "state": self.state,
            "base_pydb_id": None if self.base_pydb is None else id(self.base_pydb),
            "overlay": None if self.overlay is None else self.overlay.summary(),
            "commit": dict(self._commit_summary or {}),
        }
